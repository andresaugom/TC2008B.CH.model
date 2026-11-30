"""Polling-station model (SIMULATION_SPEC.md): time-stepped Mesa model, 1 tick = 1 simulated second.

Order of work inside a tick is fixed, for determinism:

0. external events: the earthquake, the reopening, evacuees coming back,
1. service completions (verifiers, then booths, then the urn),
2. arrivals scheduled for this tick: collision resolution by priority, then the abandonment
   decision,
3. assignment of waiting voters to free resources (verification, booths, urn),
4. metric sampling and the close / finish check.

Randomness: one master seed, split into independent numpy streams for arrivals, voter attributes,
service times and decisions, so changing one component does not reshuffle the others.

Every relevant change is appended to ``model.log`` with a gapless, increasing ``seq`` so a polling
client can ask "what happened after seq N" and never miss a transient change. A voter's vote is
never in the log or the snapshot (ballot secrecy); only ``tally()`` exposes totals.
"""

import bisect
import math
import random
from collections import deque

import mesa
import numpy as np

from . import agents as A
from .agency import Agency
from .agents import Server, Voter
from .config import TICKS_PER_MIN, Config
from .postvote import PostVote

STAGES = ("verification", "booth", "urn")


SERIES_PERIOD_S = 60  # metric sampling rate of the series
N_STREAMS = 16  # 5 original + 3 agents + 5 events + count and PREP + vote (spec 03)


class ElectionModel(mesa.Model):
    def __init__(self, config: Config | None = None, seed: int | None = None, injections=None):
        if seed is None:
            seed = random.SystemRandom().randrange(2**32)
        super().__init__(rng=seed)
        self.seed = seed
        self.config = config or Config()
        self.config.validate()
        cfg = self.config

        streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(N_STREAMS)]
        self.rng_arrivals, self.rng_attrs, self.rng_service, self.rng_decisions = streams[:4]
        self.rng_events = streams[4]
        # Appended streams (specs/00 section 1, rule 4): spawn(n) keeps the first children
        # identical when n grows, so adding a feature never reshuffles another component's draws.
        (self.rng_voters_agency, self.rng_officials, self.rng_deliberation) = streams[5:8]
        (self.rng_event_absence, self.rng_event_stall) = streams[8:10]
        (self.rng_event_booth, self.rng_event_surge, self.rng_event_quake) = streams[10:13]
        self.rng_count, self.rng_prep = streams[13:15]
        self.rng_vote = streams[15]  # categorical votes; the two-party mode keeps rng_decisions

        self.clock = 0
        self.running = True  # Mesa's flag; False once the station has finished
        self.closed = False  # no more arrivals will happen
        self.finished = False  # closed and the station is empty
        self.station_open = True  # False while closed by the earthquake
        self.voting_done = False  # closed, the station is empty (the post-vote phases follow)
        self.voting_end: int | None = None
        self.tally_revealed = False
        self.phase = "voting"
        self.post = PostVote(self) if self.config.post_vote["enabled"] else None
        self.log: list[dict] = []

        self.verifiers = [
            Server(self, "verifier", i) for i in range(cfg.resources["verifiers"]["count"])
        ]
        self.booths = [Server(self, "booth", i) for i in range(cfg.resources["booths"]["count"])]
        self.urns = [Server(self, "urn", i) for i in range(cfg.resources["urn"]["count"])]
        self.servers = {"verification": self.verifiers, "booth": self.booths, "urn": self.urns}
        self.queues = {s: deque() for s in STAGES}
        self._service = {
            s: cfg.service_distribution(r)
            for s, r in zip(STAGES, ("verifiers", "booths", "urn"), strict=True)
        }

        self._retry_returns: dict[int, list[Voter]] = {}
        self.agency = Agency(self)
        self.voters = self._create_voters()
        self.agency.init_voter_attributes(self.voters)
        self._arrivals: dict[int, list[Voter]] = {}
        for v in self.voters:
            self._arrivals.setdefault(v.arrival_tick, []).append(v)
        self._arrival_ticks = sorted(self._arrivals)
        self._next_arrival = 0

        # metric accumulators (sampled once per tick, after assignment)
        self.samples = 0
        self.queue_area = dict.fromkeys(STAGES, 0)
        self.queue_max = dict.fromkeys(STAGES, 0)
        self.collision_groups = 0
        self.tied_voters = 0
        self.waits = {s: [] for s in STAGES}  # time spent in each queue, per visit
        self.series: list[dict] = []  # one point per minute, for the in-app charts
        self.n_arrived = 0

        # earthquake: at most one per run, drawn once (geometric over minutes)
        self._quake_tick: int | None = None
        self._reopen_tick: int | None = None
        self._returns: dict[int, list[Voter]] = {}
        if cfg.p_earthquake_per_minute > 0:
            minute = int(self.rng_events.geometric(cfg.p_earthquake_per_minute))
            if minute * TICKS_PER_MIN <= cfg.open_s:
                self._quake_tick = minute * TICKS_PER_MIN
        if cfg.earthquake_at_min is not None:
            self._quake_tick = round(cfg.earthquake_at_min * TICKS_PER_MIN)
        # severity is drawn at reset from its own stream (used by the utility response model)
        self.quake_severity = (
            "strong"
            if self.rng_event_quake.random() < cfg.earthquake_response["p_strong"]
            else "minor"
        )

        # discrete random events (specs/02): the whole day's calendar is drawn at reset
        self.injections: list[dict] = []
        self._inject_at: dict[int, list[dict]] = {}
        for inj in injections or []:
            self._inject_at.setdefault(int(inj["tick"]), []).append(inj)
        self._calendar: dict[int, list[tuple[str, dict]]] = {}
        self._stall_end = 0
        self._booth_restore: dict[int, list[int]] = {}
        self.surge_voter_ids: list[int] = []
        self._build_calendar()

        if self.post:
            self._emit("phase", phase="voting")
        self._tick()  # tick 0: arrivals at the very start of the day

    # ------------------------------------------------------------------ generation

    def _arrival_ticks_for_all(self) -> np.ndarray:
        cfg = self.config
        dist = cfg.arrival_distribution()
        x = dist.sample(self.rng_arrivals, cfg.n_voters)  # minutes
        if cfg.arrival_mode == "interarrival":
            x = np.cumsum(x)
        seconds = x * TICKS_PER_MIN
        res = cfg.arrival_resolution_s
        ticks = (np.rint(seconds / res) * res).astype(np.int64)
        if cfg.arrival_mode == "instants":
            # Quantizing can round the last instants just past T: keep them inside the window
            ticks = np.minimum(ticks, (cfg.open_s // res) * res)
        return np.sort(ticks)

    def _create_voters(self) -> list[Voter]:
        return self._voters_from(self._arrival_ticks_for_all(), 1)

    def _voters_from(self, ticks, start_id: int) -> list[Voter]:
        """Voters with the given scheduled arrival ticks; attributes from rng_attrs."""
        cfg, n = self.config, len(ticks)
        u = self.rng_attrs.random((n, 7))
        random_tiebreak = cfg.priority_tiebreak == "random"
        voters = []
        for i in range(n):
            attrs = {
                "is_senior": u[i, 0] < cfg.p_senior,
                "mobility_limited": u[i, 1] < cfg.p_mobility_limited,
                "is_pregnant": u[i, 2] < cfg.p_pregnant,
                "has_infant": u[i, 3] < cfg.p_infant,
                "is_official": u[i, 4] < cfg.p_official,
                "doc_valid": u[i, 5] < cfg.p_doc_valid,
                "tiebreak": float(u[i, 6]) if random_tiebreak else start_id + i,
            }
            voters.append(Voter(self, start_id + i, int(ticks[i]), attrs))
        return voters

    # ------------------------------------------------------------------ log

    def _emit(self, etype, /, voter=None, **extra):
        self.log.append(
            {
                "seq": len(self.log) + 1,
                "t": self.clock,
                "type": etype,
                "voter_id": voter.voter_id if voter else None,
                **extra,
            }
        )

    def events_since(self, seq: int = 0) -> list[dict]:
        return self.log[seq:]

    @property
    def last_seq(self) -> int:
        return len(self.log)

    # ------------------------------------------------------------------ clock

    def step(self):
        """Mesa step: advance one simulated second (no-op once the station has finished)."""
        if not self.finished:
            self.clock += 1
            self._tick()

    def advance(self, ticks: int):
        """Advance up to ``ticks`` simulated seconds, stopping early when finished."""
        for _ in range(ticks):
            if self.finished:
                return
            self.step()

    def run_to_end(self):
        while not self.finished:
            self.step()

    def _tick(self):
        self._external_events()
        self.agency.deliver()
        self._complete_services()
        self._process_arrivals()
        self.agency.tick()
        self._assign()
        self._sample_and_check_close()
        if self.post and self.voting_done and not self.finished:
            self.post.tick()
        for inj in self._inject_at.pop(self.clock, []):
            if not self.finished:
                self._apply_injection(inj["event"], inj.get("params") or {})
        self.agency.after_assign()  # last: desk events must match the end-of-tick snapshot

    # ------------------------------------------------------------------ queues

    def _enqueue(self, stage, voter):
        voter.queued_at = self.clock
        if stage == "verification":
            self.agency.choose_lane(voter)
        self.queues[stage].append(voter)

    def schedule_retry(self, voter, tick):
        self._retry_returns.setdefault(tick, []).append(voter)

    def has_retry_pending(self) -> bool:
        return bool(self._retry_returns)

    def _retry_return(self, voter):
        self._emit("retry_return", voter)
        if not self.station_open or self.closed:
            voter.t["exit"] = self.clock
            voter.state = A.ABANDONO
            self._emit("abandon", voter, reason="closed")
            return
        if self.agency.utility:
            if not self.agency.decide_arrival(voter, len(self.queues["verification"])):
                self.agency.leave_after_balk(voter)
                return
        elif self._decides_to_abandon(len(self.queues["verification"])):
            voter.t["exit"] = self.clock
            voter.state = A.ABANDONO
            self._emit("abandon", voter, reason="queue")
            return
        voter.state = A.ESPERANDO_VERIFICACION
        self._enqueue("verification", voter)

    def _dequeue(self, stage):
        voter = self.queues[stage].popleft()
        self.waits[stage].append(self.clock - voter.queued_at)
        return voter

    # ------------------------------------------------------------------ random events (spec 02)

    def _poisson_ticks(self, rng, rate_per_h) -> list[int]:
        if rate_per_h <= 0:
            return []
        out, t = [], 0.0
        while True:
            t += float(rng.exponential(3600.0 / rate_per_h))
            if t >= self.config.open_s:
                return out
            out.append(max(1, int(t)))

    def _build_calendar(self):
        """Each event type draws its whole schedule from its own stream: disabling one leaves
        the others' ticks identical (paired ablations)."""
        re_ = self.config.random_events
        st = re_["list_stall"]
        for tick in self._poisson_ticks(self.rng_event_stall, st["rate_per_h"]):
            d = float(self.rng_event_stall.lognormal(math.log(st["median_min"] * 60), st["sigma"]))
            self._calendar.setdefault(tick, []).append(
                ("list_stall", {"duration_s": max(60, round(d))})
            )
        bo = re_["booth"]
        for tick in self._poisson_ticks(self.rng_event_booth, bo["rate_per_h"]):
            booth = int(self.rng_event_booth.integers(len(self.booths)))
            dur = float(self.rng_event_booth.gamma(3.0, bo["mean_min"] * 60 / 3.0))
            help_s = int(self.rng_event_booth.integers(bo["help_s"][0], bo["help_s"][1] + 1))
            self._calendar.setdefault(tick, []).append(
                (
                    "booth_incident",
                    {"booth": booth, "duration_s": max(60, round(dur)), "help_s": help_s},
                )
            )
        for ev in self.config.scheduled_events:
            tick, params = round(ev["at_min"] * TICKS_PER_MIN), dict(ev.get("params") or {})
            if ev["event"] == "surge":
                size = int(params.get("size", 12))
                spread = int(params.get("spread_s", re_["surge"]["spread_s"]))
                offs = self.rng_event_surge.integers(0, spread + 1, size)
                ids = self._add_voters([tick + int(o) for o in offs], from_calendar=True)
                self._calendar.setdefault(tick, []).append(("surge", {"voter_ids": ids}))
            elif ev["event"] == "list_stall":
                dur = int(params.get("duration_s", 480))
                self._calendar.setdefault(tick, []).append(("list_stall", {"duration_s": dur}))
            elif ev["event"] == "booth_incident":
                params.setdefault("booth", 0)
                params.setdefault("duration_s", 720)
                self._calendar.setdefault(tick, []).append(("booth_incident", params))
            else:
                self._calendar.setdefault(tick, []).append((ev["event"], params))
        su = re_["surge"]
        res = self.config.arrival_resolution_s
        for raw in self._poisson_ticks(self.rng_event_surge, su["rate_per_h"]):
            tick = max(res, round(raw / res) * res)  # aligned, so no surge voter precedes it
            size = su["base"] + int(self.rng_event_surge.poisson(su["poisson_mean"]))
            offsets = self.rng_event_surge.integers(0, int(su["spread_s"]) + 1, size)
            ids = self._add_voters([tick + int(o) for o in offsets], from_calendar=True)
            self._calendar.setdefault(tick, []).append(("surge", {"voter_ids": ids}))

    def _add_voters(self, ticks, from_calendar=False) -> list[int]:
        """Create extra voters (a surge) hidden in EN_CAMINO until their arrival tick."""
        res, cfg = self.config.arrival_resolution_s, self.config
        last = (cfg.open_s // res) * res
        ticks = np.sort(np.minimum((np.rint(np.asarray(ticks) / res) * res).astype(np.int64), last))
        if not from_calendar:  # live injection: strictly in the future
            ticks = np.maximum(ticks, self.clock + 1)
        new = self._voters_from(ticks, len(self.voters) + 1)
        self.agency.init_voter_attributes(new)
        self.voters.extend(new)
        for v in new:
            if v.arrival_tick not in self._arrivals:
                self._arrival_ticks.insert(
                    max(
                        bisect.bisect_left(self._arrival_ticks, v.arrival_tick), self._next_arrival
                    ),
                    v.arrival_tick,
                )
            self._arrivals.setdefault(v.arrival_tick, []).append(v)
        ids = [v.voter_id for v in new]
        self.surge_voter_ids.extend(ids)
        return ids

    def _fire(self, typ, params, injected=False):
        extra = {"injected": True} if injected else {}
        if typ == "surge":
            ids = params["voter_ids"]
            self._emit("surge", size=len(ids), voter_ids=ids, **extra)
        elif typ == "list_stall":
            dur = int(params["duration_s"])
            self._stall_end = max(self._stall_end, self.clock + dur)
            for d in self.verifiers:
                d.blocked = True
            self._emit("incident", kind="list_stall", duration_s=dur, **extra)
            self.agency.on_stall(dur)
        elif typ == "booth_incident":
            idx, dur = int(params["booth"]) % len(self.booths), int(params["duration_s"])
            booth = self.booths[idx]
            if booth.open:
                booth.open = False
                self._booth_restore.setdefault(self.clock + dur, []).append(idx)
                self._emit("booth_state", booth=idx, state="out")
                self._emit("incident", kind="booth", booth=idx, duration_s=dur, **extra)
                self.agency.on_booth_incident(idx, int(params.get("help_s", 180)))
        elif typ == "earthquake":
            self._earthquake(params.get("severity"))
        elif typ == "official_absence":
            self.agency.inject_absence(params.get("role", "escrutador_1"))

    INJECTABLE = ("earthquake", "surge", "list_stall", "booth_incident", "official_absence")

    def inject(self, event: str, params: dict | None = None) -> list[dict]:
        """Add an event at the current tick (demos). Deterministic: recorded for replay."""
        if event not in self.INJECTABLE:
            raise ValueError(f"event must be one of {list(self.INJECTABLE)}")
        if self.finished:
            raise RuntimeError("the simulation is finished")
        first = self.last_seq
        params = dict(params or {})
        self.injections.append({"tick": self.clock, "event": event, "params": params})
        self._apply_injection(event, params)
        self.agency.after_assign()
        return self.events_since(first)

    def _apply_injection(self, event, params):
        params = dict(params)
        self._emit("injected", event=event, params=params)
        if event == "surge":
            size = int(params.get("size", 12))
            spread = int(params.get("spread_s", self.config.random_events["surge"]["spread_s"]))
            offsets = self.rng_attrs.integers(0, spread + 1, size)
            ids = self._add_voters([self.clock + 1 + int(o) for o in offsets])
            self._fire("surge", {"voter_ids": ids}, injected=True)
        elif event == "list_stall":
            self._fire("list_stall", {"duration_s": int(params.get("duration_s", 480))}, True)
        elif event == "booth_incident":
            self._fire(
                "booth_incident",
                {
                    "booth": int(params.get("booth", 0)),
                    "duration_s": int(params.get("duration_s", 720)),
                    "help_s": int(params.get("help_s", 180)),
                },
                True,
            )
        else:
            self._fire(event, params, True)

    # ------------------------------------------------------------------ phase 0: earthquake

    def _external_events(self):
        t = self.clock
        if t == self._quake_tick:
            self._fire("earthquake", {})
        if t == self._reopen_tick:
            self.station_open = True
            self._emit("station_reopened")
            if self._quake_extras():
                self._emit("urn_opened")
                self._emit("incident_resolved", kind="earthquake")
            self.agency.on_reopen()
        for voter in self._returns.pop(t, []):
            self._return(voter)
        for voter in self._retry_returns.pop(t, []):
            self._retry_return(voter)
        for typ, params in self._calendar.pop(t, []):
            self._fire(typ, params)
        if t == self._stall_end and any(d.blocked for d in self.verifiers):
            for d in self.verifiers:
                d.blocked = False
            self._emit("incident_resolved", kind="list_stall")
        for idx in self._booth_restore.pop(t, []):
            self.booths[idx].open = True
            self._emit("booth_state", booth=idx, state="ok")
            self._emit("incident_resolved", kind="booth", booth=idx)

    def _earthquake(self, severity=None):
        """Evacuate: queues and servers are emptied and a vote being cast is voided.

        Legacy model (``return_model: coin``): fixed closure, a coin per evacuee at evacuation.
        Utility model (specs/02 7.3): severity sets the closure, the return is decided on return.
        """
        cfg, er = self.config, self.config.earthquake_response
        utility = er["return_model"] == "utility"
        severity = severity or self.quake_severity
        if utility:
            mean_s = er["closure_min"][severity] * TICKS_PER_MIN
            closure = max(1, round(float(self.rng_event_quake.gamma(3.0, mean_s / 3.0))))
        else:
            closure = cfg.closure_minutes * TICKS_PER_MIN
        if self.voting_done:  # during the count, acta or PREP: nobody to evacuate, tasks pause
            if self.post and not self.post.done:
                self.post.shift(closure)
                self._emit("incident", kind="earthquake", duration_s=closure, severity=severity)
            return
        self.station_open = False
        self.agency.on_quake(severity)
        affected = self.inside()
        extras = self._quake_extras()
        self._emit(
            "earthquake",
            affected_voters=[v.voter_id for v in affected],
            **({"severity": severity} if extras else {}),
        )
        if extras:  # new events only when a spec-02 feature is on (default logs stay identical)
            self._emit("incident", kind="earthquake", duration_s=closure, severity=severity)
            self._emit("urn_sealed")
        for stage, queue in self.queues.items():
            self.waits[stage].extend(self.clock - v.queued_at for v in queue)
            queue.clear()
        for server in (*self.verifiers, *self.booths, *self.urns):
            server.voter = None
        for voter in affected:
            voter.slot, voter.evacuated, voter.lane = None, True, None
            voter.vote = None  # a vote being cast is voided
            if utility:
                will_return = None  # decided on return, with information
                voter.state = A.EVACUADO
                back = self.clock + closure + round(float(self.rng_event_quake.uniform(60, 300)))
                self._returns.setdefault(back, []).append(voter)
            else:
                will_return = bool(self.rng_decisions.random() < cfg.p_return)
                if will_return:
                    voter.state = A.EVACUADO
                    back = self.clock + closure
                    back += int(self.rng_decisions.integers(1, 6)) * TICKS_PER_MIN
                    self._returns.setdefault(back, []).append(voter)
                else:
                    voter.state = A.ABANDONO_SISMO
                    voter.t["exit"] = self.clock
            self._emit("evacuated", voter, will_return=will_return)
        self._reopen_tick = self.clock + closure

    def _quake_extras(self) -> bool:
        return (
            self.config.earthquake_response["return_model"] == "utility"
            or self.config.officials["enabled"]
        )

    A1 = (
        -0.5,
        0.8,
        1.0,
        0.6,
        1.5,
    )  # a0..a4 (placeholders; a0 tuned so the mean return is ~0.6-0.7)

    def _return_probability(self, voter) -> float:
        a0, a1, a2, a3, a4 = self.A1
        w_min = self.agency.estimate_wait("verification", len(self.queues["verification"])) / 60
        to_close = self.config.open_duration_min - self.clock / TICKS_PER_MIN
        z = (
            a0
            + a1 * voter.stages_completed
            + a2 * voter.civic
            - a3 * w_min / 10
            - a4 * (1.0 if to_close < 30 else 0.0)
        )
        return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))

    def _return(self, voter):
        """An evacuee comes back and decides again whether to queue."""
        self._emit("return", voter)
        er = self.config.earthquake_response
        if er["return_model"] == "utility":
            p = self._return_probability(voter)
            stays = bool(self.rng_deliberation.random() < p)
            voter.history.append(
                {
                    "t": self.clock,
                    "rule": "V8",
                    "inputs": {"p_return": round(p, 3)},
                    "outcome": "return" if stays else "leave",
                }
            )
            if stays and self.agency.utility:
                stays = self.agency.decide_arrival(voter, len(self.queues["verification"]))
            if not stays:
                voter.t["exit"] = self.clock
                voter.state = A.ABANDONO_SISMO
                self._emit("abandon", voter, reason="return")
                return
        elif self._decides_to_abandon(len(self.queues["verification"])):
            voter.t["exit"] = self.clock
            voter.state = A.ABANDONO_SISMO
            self._emit("abandon", voter, reason="return")
            return
        stage = "verification"
        if er["resume_policy"] == "continue_stage":
            stage = (
                "urn" if "booth_end" in voter.t else "booth" if "verif_end" in voter.t else stage
            )
        voter.state = {
            "verification": A.ESPERANDO_VERIFICACION,
            "booth": A.ESPERANDO_MAMPARA,
            "urn": A.ESPERANDO_URNA,
        }[stage]
        self._enqueue(stage, voter)
        if self._quake_extras():
            self._emit("requeued", voter, stage=stage)  # which queue the evacuee rejoined

    # ------------------------------------------------------------------ phase 1: completions

    def _complete_services(self):
        t = self.clock
        for server in (*self.verifiers, *self.booths, *self.urns):
            if server.voter is not None and server.busy_until <= t:
                getattr(self, f"_finish_{server.kind}")(server)

    def _finish_verifier(self, server):
        voter, server.voter, voter.slot = server.voter, None, None
        voter.t["verif_end"] = self.clock
        self.agency.desk_ended(server, self.clock - voter.t["verif_start"])
        self._emit("end_verification", voter, resource=server.index)
        if not voter.doc_valid and self.config.doc_check_stage == "verification":
            self._reject_document(voter)
            return
        voter.state = A.ESPERANDO_MAMPARA
        self._enqueue("booth", voter)

    def _finish_booth(self, server):
        voter, server.voter, voter.slot = server.voter, None, None
        voter.t["booth_end"] = self.clock
        voter.state = A.ESPERANDO_URNA
        self._emit("end_booth", voter, resource=server.index)
        self._enqueue("urn", voter)

    def _finish_urn(self, server):
        voter, server.voter, voter.slot = server.voter, None, None
        voter.t["urn_end"] = self.clock
        voter.t["exit"] = self.clock
        voter.state = A.FINALIZADO
        self._emit("end_urn", voter, resource=server.index)
        self._emit("exit", voter, outcome=A.VOTED)

    def _reject_document(self, voter):
        voter.t["exit"] = self.clock
        voter.state = A.DOCUMENTO_INVALIDO
        self._emit("invalid_document", voter)

    # ------------------------------------------------------------------ phase 2: arrivals

    def _process_arrivals(self):
        ticks = self._arrival_ticks
        if self._next_arrival >= len(ticks) or ticks[self._next_arrival] != self.clock:
            return
        group = self._arrivals[ticks[self._next_arrival]]
        self._next_arrival += 1
        if len(group) > 1:
            group = sorted(group, key=Voter.priority_key)
            self.collision_groups += 1
            self.tied_voters += len(group)
            self._emit("collision_resolved", voter_ids=[v.voter_id for v in group])
        for voter in group:
            self._arrive(voter)

    def _arrive(self, voter):
        voter.t["arrival"] = self.clock
        self.n_arrived += 1
        self._emit("arrival", voter, **voter.flags())
        if not self.station_open:
            voter.t["exit"] = self.clock
            voter.state = A.ABANDONO
            self._emit("abandon", voter, reason="closed")
            return
        if self.agency.utility:
            if not self.agency.decide_arrival(voter, len(self.queues["verification"])):
                self.agency.leave_after_balk(voter)
                return
        elif self._decides_to_abandon(len(self.queues["verification"])):
            voter.t["exit"] = self.clock
            voter.state = A.ABANDONO
            self._emit("abandon", voter, reason="queue")
            return
        voter.state = A.ESPERANDO_VERIFICACION
        self._enqueue("verification", voter)

    def _decides_to_abandon(self, queue_len: int) -> bool:
        """Baseline rule (5.4): probability grows with the verification queue length."""
        ab, n = self.config.abandonment, self.config.n_voters
        low, mid = ab["thresholds"]
        if ab["rule"] == "queue_fraction":
            low, mid = round(n * low), round(n * mid)
        p_low, p_mid, p_high = ab["probabilities"]
        p = p_low if queue_len < low else p_mid if queue_len < mid else p_high
        return bool(self.rng_decisions.random() < p)  # one draw per arrival, always

    # ------------------------------------------------------------------ phase 3: assignment

    def _service_ticks(self, stage: str) -> int:
        dist, unit = self._service[stage]
        return max(1, round(float(dist.sample(self.rng_service)) * unit))

    def _assign(self):
        self._assign_verifiers()
        self._assign_booths()
        self._assign_urns()

    def _free(self, servers):
        return [s for s in servers if s.voter is None and s.open]

    def _occupy(self, server, voter, stage):
        server.voter, voter.slot = voter, server.index
        ticks = self._service_ticks(stage)
        if stage == "verification":
            ticks = max(1, round(ticks * self.agency.service_scale(server)))
            self.agency.desk_started(server)
        else:
            self.agency.observe(stage, ticks)
        server.busy_until = self.clock + ticks

    def _assign_verifiers(self):
        queue = self.queues["verification"]
        random_choice = self.config.resources["verifiers"].get("choice") == "random_free"
        while queue:
            free = [
                s for s in self._free(self.verifiers) if self.agency.can_serve(s) and not s.blocked
            ]
            if not free:
                return
            if self.agency.per_desk:
                started = False
                for server in free:
                    lane = self.agency.lane_members(server.index)
                    if lane:
                        queue.remove(lane[0])
                        self._start_verification(server, lane[0])
                        started = True
                if not started:
                    return
                continue
            server = free[int(self.rng_decisions.integers(len(free)))] if random_choice else free[0]
            self._start_verification(server, self._dequeue("verification"))

    def _start_verification(self, server, voter):
        if self.agency.per_desk:  # lane members are removed from the queue by the caller
            self.waits["verification"].append(self.clock - voter.queued_at)
        voter.lane = None
        voter.t["verif_start"] = self.clock
        voter.state = A.VERIFICANDO
        self._occupy(server, voter, "verification")
        self._emit("start_verification", voter, resource=server.index)

    def _assign_booths(self):
        queue = self.queues["booth"]
        while queue and self._free(self.booths):
            voter = self._dequeue("booth")
            # Baseline: the document is checked when a booth is available for the voter
            if not voter.doc_valid:
                voter.t["booth_start"] = voter.t["booth_end"] = self.clock
                self._reject_document(voter)
                continue
            server = self._free(self.booths)[0]
            voter.t["booth_start"] = self.clock
            voter.state = A.EN_MAMPARA
            self._occupy(server, voter, "booth")
            self._emit("start_booth", voter, resource=server.index)

    def _assign_urns(self):
        queue = self.queues["urn"]
        pres = self.agency.posts["presidente"] if self.agency.on else None
        if (
            self.config.staffing["urn_requires_presidente"]
            and pres is not None
            and pres.state == "INCIDENTE"
        ):
            return  # the presidente operates the urn while handling an incident
        while queue and self._free(self.urns):
            voter = self._dequeue("urn")
            server = self._free(self.urns)[0]
            voter.t["urn_start"] = self.clock
            voter.state = A.EN_URNA
            # X_i ~ Bernoulli(p_A), drawn when the voter reaches the urn
            voter.vote = self.cast_vote(self.rng_decisions)
            self._occupy(server, voter, "urn")
            self._emit("start_urn", voter, resource=server.index)

    # ------------------------------------------------------------------ phase 4: sampling

    def _sample_and_check_close(self):
        if self.voting_done:
            return  # the post-vote phases do not count as voting time in the indicators
        self.samples += 1
        for stage, q in self.queues.items():
            self.queue_area[stage] += len(q)
            self.queue_max[stage] = max(self.queue_max[stage], len(q))
        for server in (*self.verifiers, *self.booths, *self.urns):
            if server.open:
                server.open_ticks += 1
            if server.voter is not None:
                server.busy_ticks += 1

        if self.clock % SERIES_PERIOD_S == 0:
            self._record_series()
        if not self.closed and self.clock >= self.config.open_s:
            if self._next_arrival >= len(self._arrival_ticks):
                self.closed = True
                self._emit("close")
                if self.post:
                    self.phase = "closing"
                    self._emit("phase", phase="closing")
        if (
            self.closed
            and self.station_open
            and not self._returns
            and not self._retry_returns
            and not self.inside_ids()
        ):
            self.voting_done = True
            self.voting_end = self.clock
            if self.post is None:
                self.finished = True
                self.running = False
            else:
                self.post.start()

    def phase_now(self) -> str:
        if self.post is not None and self.voting_done:
            return self.phase
        if self.finished:
            return "done"
        if self.agency.on and self.agency.station_state == "installing":
            return "installing"
        return "closing" if self.closed else "voting"

    def _record_series(self):
        w = self.waits["verification"]
        point = {"t": self.clock, "arrivals": self.n_arrived}
        point["wait_p50"] = float(np.median(w)) if w else None
        for stage, servers in self.servers.items():
            point[f"queue_{stage}"] = len(self.queues[stage])
            usable = [x for x in servers if x.open] or list(servers)
            point[f"utilization_{stage}"] = sum(x.voter is not None for x in usable) / len(usable)
        self.series.append(point)

    # ------------------------------------------------------------------ read side

    def inside(self) -> list[Voter]:
        return [v for v in self.voters if v.state in A.ZONE]

    def inside_ids(self) -> list[int]:
        return [v.voter_id for v in self.inside()]

    @property
    def is_open(self) -> bool:
        return not self.closed

    def counters(self) -> dict:
        by = {"arrived": 0, "voted": 0, "abandoned": 0, "invalid": 0, "abandoned_earthquake": 0}
        for v in self.voters:
            if v.state != A.EN_CAMINO:
                by["arrived"] += 1
            if v.state == A.FINALIZADO:
                by["voted"] += 1
            elif v.state == A.ABANDONO:
                by["abandoned"] += 1
            elif v.state == A.DOCUMENTO_INVALIDO:
                by["invalid"] += 1
            elif v.state == A.ABANDONO_SISMO:
                by["abandoned_earthquake"] += 1
        return by

    def snapshot(self) -> dict:
        """Full current state, for a client to (re)synchronise. Logical positions only (8.3)."""
        queue_pos = {v.voter_id: i for q in self.queues.values() for i, v in enumerate(q)}
        slot = lambda s: {  # noqa: E731
            "id": s.index,
            "state": s.state,
            "busy_until": s.busy_until if s.voter else None,
            "voter": s.voter.voter_id if s.voter else None,
        }
        voters = []
        for v in self.inside():
            index = v.slot if v.slot is not None else queue_pos[v.voter_id]
            voters.append(
                {
                    "id": v.voter_id,
                    "state": v.state,
                    "location": {"zone": A.ZONE[v.state], "index": index},
                    **v.flags(),
                    "patience_s": round(v.patience_s),
                    "retries_left": v.retries_left,
                    **({"lane": v.lane} if v.lane is not None else {}),
                }
            )
        return {
            "clock_s": self.clock,
            "open": self.is_open,
            "station_open": self.station_open,
            "finished": self.finished,
            "seq": self.last_seq,
            "queues": {s: [v.voter_id for v in q] for s, q in self.queues.items()},
            "resources": {
                "verifiers": [slot(s) for s in self.verifiers],
                "booths": [slot(s) for s in self.booths],
                "urn": [slot(s) for s in self.urns],
            },
            "voters": voters,
            "counters": self.counters(),
            "phase": self.phase_now(),
            "prep": dict(self.post.prep) if self.post else {"stage": None, "attempt": 0},
            **self.agency.snapshot(),
        }

    NULL_VOTE = -1

    def cast_vote(self, rng2) -> int:
        """One secret vote. Two-party default: Bernoulli(p_vote_A) on ``rng2`` (as always).
        Multi-party / null votes: categorical on ``rng_vote``; the party index, or NULL_VOTE."""
        cfg = self.config
        if not cfg.multi_party:
            return int(rng2.random() < cfg.p_vote_A)
        if cfg.p_null > 0 and self.rng_vote.random() < cfg.p_null:
            return self.NULL_VOTE
        p = np.array([cfg.shares()[x] for x in cfg.parties])
        return int(self.rng_vote.choice(len(p), p=p))

    def tally(self) -> dict:
        """Aggregate vote counts. Not exposed before the tally is revealed (see metrics)."""
        cfg = self.config
        if cfg.multi_party:  # {party: votes, ..., "null": votes}
            out = {p: 0 for p in cfg.parties}
            out["null"] = 0
            for v in self.voters:
                if v.vote == self.NULL_VOTE:
                    out["null"] += 1
                elif v.vote is not None:
                    out[cfg.parties[v.vote]] += 1
            return out
        a = sum(1 for v in self.voters if v.vote == 1)
        b = sum(1 for v in self.voters if v.vote == 0)
        return {"A": a, "B": b}
