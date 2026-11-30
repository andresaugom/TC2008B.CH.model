"""Officials, voter autonomy and communication (specs/01). Hooks are called by ElectionModel.

Everything here is inactive unless the matching config flag is on, and draws only from the
streams appended after the original five (so default runs are unchanged).
"""

import math
from collections import Counter

import numpy as np
from scipy import stats

from . import agents as A
from .bus import Bus

STAGE_RESOURCE = {"verification": "verifiers", "booth": "booths", "urn": "urn"}
Q_HELP, HELP_AFTER_S, HELP_COOLDOWN_S = 6, 120, 600
Q_BREAK, BREAK_RETRY_S = 2, 300
COURTESY_PERIOD_S = 15


def _group(role: str) -> str:
    return "escrutador" if role.startswith("escrutador") else role.split("_")[0]


class Agency:
    def __init__(self, model):
        self.m = model
        cfg = model.config
        self.cfg = cfg
        self.off = cfg.officials
        self.staff = cfg.staffing
        self.ag = cfg.agents
        self.on = bool(self.off["enabled"])
        self.per_desk = self.ag["queue_discipline"] == "per_desk"
        self.utility = self.ag["decision_model"] == "utility"
        self.counts: Counter = Counter()
        self.bus = Bus(model)
        self.officials: list[A.Official] = []
        self.station_state = "open"
        self.posts: dict[str, A.Official | None] = dict.fromkeys(A.BOARD_POSTS)
        self._desk_last: dict[int, tuple] = {}
        self.es = {  # EWMA of observed service times (s), seeded with the configured mean
            st: model._service[st][0].mean() * model._service[st][1] for st in model._service
        }
        self.quiet_reviews = 0
        self.recruit_attempts = 0
        self.next_recruit = None
        self.setup_done = 0
        self.next_review = self.staff["review_period_s"]
        self.pending_quake_return: dict[int, int] = {}
        self.board_err: list[float] = []
        h = self.bus.handlers
        h.update(
            ANNOUNCE_WAIT=self._on_announce,
            REQUEST_BREAK=self._on_request_break,
            BREAK_GRANTED=self._on_break_granted,
            BREAK_DENIED=lambda msg: None,
            REQUEST_HELP=self._on_request_help,
            INCIDENT_REPORT=self._on_incident_report,
            OPEN_DESK=self._on_open_desk,
            CLOSE_DESK=self._on_close_desk,
            YIELD_OFFER=self._on_yield_offer,
            YIELD_ACCEPT=self._on_yield_accept,
            YIELD_DECLINE=lambda msg: None,
            RECRUIT_CALL=self._on_recruit_call,
            EVACUATE=lambda msg: None,
            REOPEN=lambda msg: None,
        )
        if self.on:
            self._setup_officials()

    # ------------------------------------------------------------------ setup

    def _setup_officials(self):
        m, cfg, o = self.m, self.cfg, self.off
        absence = cfg.random_events["absence"]["enabled"]
        n_desks = self.staff["max_open_desks"] if self.staff["adaptive"] else None
        if n_desks is not None:
            have = len(m.verifiers)
            for i in range(have, n_desks):
                m.verifiers.append(A.Server(m, "verifier", i))
        cv = o["cv_skill"]
        for i, role in enumerate(A.ROLES):
            skill = float(m.rng_officials.gamma(1 / cv**2, cv**2)) if cv > 0 else 1.0
            off = A.Official(m, i + 1, role, skill, "board" if i < 4 else "suplente")
            u_abs, u_late, e_late = (float(x) for x in m.rng_event_absence.random(3))
            u_slow, e_slow = (float(x) for x in m.rng_event_absence.random(2))
            if role in o["force_absent"]:
                off.state = A.AUSENTE
            elif absence:
                pa = o["p_absent"][_group(role)]
                if u_abs < pa:
                    off.state = A.AUSENTE
                elif u_late < o["p_late"]:
                    off.state = A.LLEGANDO
                    off.arrives_at = max(
                        1, round(float(stats.gamma.ppf(e_late, 2.0)) * o["late_mean_min"] / 2 * 60)
                    )
                else:
                    off.state = A.INSTALANDO
                if role == "presidente" and u_slow < o["setup"]["p_slow"]:
                    self.setup_done = round(
                        float(stats.gamma.ppf(e_slow, 2.0))
                        * o["setup"]["remaining_mean_min"]
                        / 2
                        * 60
                    )
            else:
                off.state = A.INSTALANDO
            self.officials.append(off)
        self.station_state = "installing"
        self._emit_state("station")
        self._compact()
        self._initial_desks()
        for off in self.officials:
            self._emit_official(off)
        self._try_open()

    def _initial_desks(self):
        ops = self.operators()
        base = self.cfg.resources["verifiers"]["count"]
        for d in self.m.verifiers:
            d.open = d.index < base and d.index < len(ops)
        self._bind_operators()

    # ------------------------------------------------------------------ roles

    def suplentes(self):
        return [o for o in self.officials if o.present and o.role.startswith("suplente")]

    def operators(self):
        ops = [self.posts[p] for p in ("secretario", "escrutador_1", "escrutador_2")]
        return [o for o in ops if o] + self.suplentes()

    def _bind_operators(self):
        ops = self.operators()
        for o in self.officials:
            o.desk = None
        for d in self.m.verifiers:
            d.operator = ops[d.index] if d.index < len(ops) else None
            if d.operator:
                d.operator.desk = d.index

    def _compact(self):
        """Replacement chain (3.5): present board members first, then suplentes, in order."""
        present = [o for o in self.officials if o.present]
        board = [o for o in present if o.base_role in A.BOARD_POSTS or o.origin == "fila"]
        board.sort(key=lambda o: A.ROLES.index(o.base_role) if o.base_role in A.ROLES else 9)
        sup = [o for o in present if o.base_role.startswith("suplente")]
        order = board + sup
        self.posts = dict.fromkeys(A.BOARD_POSTS)
        for post, o in zip(A.BOARD_POSTS, order, strict=False):
            self.posts[post] = o
        k = 0
        for o in order[4:]:
            k += 1
            o.role = f"suplente_{k}"
        for post, o in self.posts.items():
            if o:
                o.role = post

    def vacancies(self) -> list[str]:
        return [p for p, o in self.posts.items() if o is None]

    def _late_arrival(self, off):
        off.state = A.INSTALANDO if self.station_state == "installing" else A.LIBRE
        vacant = self.vacancies()
        if vacant:
            post = off.base_role if off.base_role in vacant else vacant[0]
            self.posts[post] = off
            off.role = post
        else:
            taken = {int(o.role.split("_")[1]) for o in self.suplentes() if o is not off}
            off.role = f"suplente_{next(k for k in range(1, 99) if k not in taken)}"
        self._bind_operators()
        self._emit_official(off)
        self._try_open()

    def _try_open(self):
        if self.station_state != "installing":
            return
        if self.m.clock < self.setup_done:
            return
        staffed = not self.vacancies()
        exhausted = self.recruit_attempts >= 5 and any(o.present for o in self.officials)
        if staffed or exhausted:
            self.station_state = "open"
            for o in self.officials:
                if o.state == A.INSTALANDO:
                    o.state = A.LIBRE
                    self._emit_official(o)
            self._emit_state("station")

    # ------------------------------------------------------------------ events

    def _emit_state(self, what):
        if what == "station":
            self.m._emit("station_state", state=self.station_state)

    def _emit_official(self, o):
        self.m._emit(
            "official_state", official_id=o.official_id, role=o.role, state=o.state, post=o.post
        )
        o.history.append({"t": self.m.clock, "rule": "state", "outcome": o.state, "role": o.role})

    def _set_state(self, o, state):
        if o.state != state:
            o.state = state
            self._emit_official(o)

    def set_post_vote_state(self, who, state):
        """Officials' states after the vote (specs/04 section 4)."""
        if not self.on:
            return
        groups = {
            "count": ("secretario", "escrutador_1", "escrutador_2"),
            "acta": ("secretario", "presidente"),
            "deliver": ("presidente",),
            "all": tuple(A.BOARD_POSTS),
        }[who]
        for post in groups:
            o = self.posts.get(post)
            if o is not None and o.present:
                self._set_state(o, state)
        if who == "all":
            for o in self.suplentes():
                self._set_state(o, state)

    def _president(self):
        return self.posts["presidente"]

    # ------------------------------------------------------------------ hooks: desks

    def can_serve(self, desk) -> bool:
        if not self.on:
            return True
        return (
            self.station_state in ("open", "closing")
            and desk.open
            and desk.operator is not None
            and desk.operator.available
        )

    def service_scale(self, desk) -> float:
        if not self.on or desk.operator is None:
            return 1.0
        f = self.off["fatigue"]
        return desk.operator.skill * (1 + f["phi"] * desk.operator.fatigue)

    def desk_started(self, desk):
        if self.on and desk.operator:
            self._set_state(desk.operator, A.ATENDIENDO)

    def desk_ended(self, desk, duration):
        a = 0.2
        self.es["verification"] = (1 - a) * self.es["verification"] + a * duration
        if self.on and desk.operator and desk.operator.state == A.ATENDIENDO:
            self._set_state(desk.operator, A.LIBRE)

    def observe(self, stage, duration):
        if stage != "verification":
            a = 0.2
            self.es[stage] = (1 - a) * self.es[stage] + a * duration

    def open_desks(self):
        return [d for d in self.m.verifiers if d.open]

    def n_active(self, stage):
        servers = self.m.servers[stage]
        if stage == "verification" and self.on:
            return max(1, sum(1 for d in servers if d.open and d.operator is not None))
        return max(1, len(servers))

    # ------------------------------------------------------------------ hooks: voters

    def init_voter_attributes(self, voters):
        n = len(voters)
        rng, ag = self.m.rng_voters_agency, self.ag
        patience = rng.gamma(3.0, 25.0 / 3.0, n) * 60
        civic = rng.beta(4, 2, n)
        for v, p, c in zip(voters, patience, civic, strict=True):
            v.patience_s, v.civic = float(p), float(c)
            v.retries_left = ag["retry"]["max_retries"] if ag["retry"]["enabled"] else 0

    def _w_hat(self, voter, stage, position):
        """The voter's noisy wait estimate for ``stage`` (perception, specs/01 4.2)."""
        noise = float(self.m.rng_deliberation.normal(0, 0.25))
        n = self.n_active(stage)
        return max(0.0, (position + 1) * self.es[stage] / n * (1 + noise))

    def decide_arrival(self, voter, queue_len):
        """V1. Returns True if the voter stays. Uses rng_deliberation only."""
        board = self.bus.board_view()
        fresh = (
            self.ag["notice_board"]["enabled"]
            and board["age_s"] is not None
            and board["age_s"] <= self.ag["notice_board"]["max_age_s"]
            and board["verification_s"] is not None
        )
        source = "board" if fresh else "own"
        w = board["verification_s"] if fresh else self._w_hat(voter, "verification", queue_len)
        b = self.ag["balk"]
        tol = b["tolerance_frac"] * voter.patience_s
        z = b["kappa_per_min"] * (tol - w) / 60.0
        p_stay = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))
        stay = bool(self.m.rng_deliberation.random() < p_stay)
        voter.history.append(
            {
                "t": self.m.clock,
                "rule": "V1",
                "inputs": {"wait_est_s": round(w), "source": source, "p_stay": round(p_stay, 3)},
                "outcome": "stay" if stay else "balk",
            }
        )
        if not stay:
            self.counts["balks"] += 1
            self.m._emit("balk", voter, estimate_s=round(w), patience_s=round(voter.patience_s))
        return stay

    def choose_lane(self, voter):
        """V2 (soft-min of lane lengths) when per_desk; None otherwise."""
        if not self.per_desk:
            return None
        desks = [d for d in self.m.verifiers if d.open] or list(self.m.verifiers)
        lens = {d.index: 0 for d in desks}
        for v in self.m.queues["verification"]:
            if v.lane in lens:
                lens[v.lane] += 1
        w = np.exp(-np.array([lens[d.index] for d in desks], dtype=float))
        pick = self.m.rng_deliberation.choice(len(desks), p=w / w.sum())
        voter.lane = desks[int(pick)].index
        return voter.lane

    def lane_members(self, lane):
        return [v for v in self.m.queues["verification"] if v.lane == lane]

    # ------------------------------------------------------------------ tick phases

    def deliver(self):
        self.bus.deliver()

    def tick(self):
        """Phase 4: deliberation of officials and voters; bookkeeping."""
        t = self.m.clock
        if self.on:
            self._officials_tick(t)
        self._voters_tick(t)

    def after_assign(self):
        """End of tick: desk states are logged after assignment, so events match the snapshot."""
        if self.on:
            self._emit_desk_changes()

    def _officials_tick(self, t):
        f = self.off["fatigue"]
        for o in self.officials:
            if o.state == A.LLEGANDO and t >= o.arrives_at:
                self._late_arrival(o)
            if o.state == A.ATENDIENDO:
                o.fatigue = min(1.0, o.fatigue + 1 / f["tau_up_s"])
                o.busy_ticks += 1
            elif o.present:
                o.fatigue = max(0.0, o.fatigue - 1 / f["tau_down_s"])
            if o.state in (A.DESCANSO, A.TRASLADO) and t >= o.break_until:
                self._set_state(o, A.LIBRE)
            if o.state == A.INCIDENTE and t >= o.break_until:
                self._set_state(o, A.LIBRE)
            if o.state == A.EVACUADO and t >= self.pending_quake_return.get(o.official_id, 10**12):
                self.pending_quake_return.pop(o.official_id, None)
                self._set_state(o, A.INSTALANDO if self.station_state == "installing" else A.LIBRE)
        if self.station_state == "installing":
            self._try_open()
            if t >= self.off["recruit_after_s"] and self.vacancies() and self.recruit_attempts < 5:
                if self.next_recruit is None or t >= self.next_recruit:
                    self._recruit()
        if self.station_state == "open" and self.m.closed:
            self.station_state = "closing"
            self._emit_state("station")
        if self.station_state in ("open", "closing"):
            self._desk_rules(t)
            if t >= self.next_review:
                self.next_review += self.staff["review_period_s"]
                self._review()
        if self.station_state == "closing" and self.m.voting_done:
            self.station_state = "closed"
            self._emit_state("station")

    def _lane_len(self, desk):
        q = self.m.queues["verification"]
        return len(self.lane_members(desk.index)) if self.per_desk else len(q)

    def _desk_rules(self, t):
        pres = self._president()
        if pres is None:
            return
        f = self.off["fatigue"]
        for d in self.m.verifiers:
            op = d.operator
            if op is None or not d.open or op.state not in (A.LIBRE, A.ATENDIENDO):
                continue
            ll = self._lane_len(d)
            # O2: ask for a break
            if (
                op.fatigue >= f["f_break"]
                and ll <= Q_BREAK
                and d.voter is None
                and t >= op.next_check
                and op is not pres
            ):
                op.next_check = t + BREAK_RETRY_S
                self.bus.send(op, pres, "REQUEST_BREAK")
            # O3: ask for help when the lane stays long
            if ll >= Q_HELP:
                since = getattr(d, "long_since", None)
                if since is None:
                    d.long_since = t
                elif t - since >= HELP_AFTER_S and t >= getattr(op, "help_next", 0):
                    op.help_next = t + HELP_COOLDOWN_S
                    self.bus.send(op, pres, "REQUEST_HELP", {"reason": "long_lane"})
            else:
                d.long_since = None

    # -- presidente's handlers

    def _on_request_break(self, msg):
        pres, op = self._president(), msg["from"]
        if pres is None or not pres.available:
            self.bus.send(pres or op, op, "BREAK_DENIED")
            return
        n_after = sum(
            1
            for d in self.m.verifiers
            if d.open and d.operator not in (None, op) and d.operator.available
        )
        ok = n_after >= self.staff["min_open_desks"] and op.state == A.LIBRE
        self.bus.send(pres, op, "BREAK_GRANTED" if ok else "BREAK_DENIED")
        self._log(op, "P4", {"open_after": n_after}, "granted" if ok else "denied")

    def _on_break_granted(self, msg):
        op = msg["to"]
        if op.state != A.LIBRE:
            return
        f = self.off["fatigue"]
        length = float(self.m.rng_officials.gamma(4.0, f["break_mean_min"] * 60 / 4.0))
        op.break_until = self.m.clock + max(1, round(length))
        op.breaks += 1
        self.counts["breaks"] += 1
        self._set_state(op, A.DESCANSO)

    def estimate_wait(self, stage, position) -> float:
        """Deterministic wait estimate used by decisions that need no perception noise."""
        return position * self.es[stage] / self.n_active(stage)

    def on_stall(self, dur):
        """RE3: operators report the halted list; the presidente attends (O4, P5)."""
        if not self.on:
            return
        pres = self._president()
        if pres is None:
            return
        for d in self.m.verifiers:
            if d.open and d.operator is not None and d.operator is not pres:
                self.bus.send(d.operator, pres, "INCIDENT_REPORT", {"kind": "list_stall"})
                break  # one report is enough; the rest see the same halt

    def _on_incident_report(self, msg):
        pres = self._president()
        if pres is not None and pres.state == A.LIBRE:
            pres.break_until = self.m.clock + int(self.m.rng_officials.integers(60, 181))
            self._set_state(pres, A.INCIDENTE)

    def on_booth_incident(self, booth, help_s):
        """RE4: the booth asks for help; an escrutador walks over (TRASLADO) for ``help_s``."""
        if not self.on:
            return
        pres = self._president()
        if pres is None:
            return
        self.bus.send(
            {"kind": "booth", "id": booth},
            pres,
            "REQUEST_HELP",
            {"reason": "booth", "help_s": help_s},
        )

    def _dispatch_to_booth(self, help_s):
        cands = [
            d.operator
            for d in self.m.verifiers
            if d.operator is not None and d.operator.state == A.LIBRE and d.voter is None
        ]
        cands.sort(key=lambda o: (not o.role.startswith("escrutador"), o.official_id))
        if not cands:
            return
        o = cands[0]
        o.break_until = self.m.clock + help_s
        self._set_state(o, A.TRASLADO)

    def inject_absence(self, role):
        """A mid-day absence: the official leaves and the replacement chain re-runs."""
        for o in self.officials:
            if o.role == role and o.present:
                o.state = A.AUSENTE
                self._compact()
                self._bind_operators()
                self._emit_official(o)
                for x in self.officials:
                    if x is not o and x.present:
                        self._emit_official(x)
                return

    def _on_request_help(self, msg):
        pres = self._president()
        if pres is None:
            return
        if msg["payload"].get("reason") == "booth":
            self._dispatch_to_booth(int(msg["payload"].get("help_s", 180)))
            return
        if self.staff["adaptive"] and self._open_one_desk(pres):
            return
        if pres.state == A.LIBRE:
            lo, hi = 60, 180
            pres.break_until = self.m.clock + int(self.m.rng_officials.integers(lo, hi + 1))
            self._set_state(pres, A.INCIDENTE)

    # -- adaptive staffing (P3) and review (P2)

    def _stage_wait(self, stage):
        n = len(self.m.queues[stage])
        return n * self.es[stage] / self.n_active(stage)

    def _review(self):
        pres = self._president()
        if pres is None:
            return
        est = {s: round(self._stage_wait(s)) for s in ("verification", "booth", "urn")}
        payload = {
            "verification_s": est["verification"],
            "booth_s": est["booth"],
            "urn_s": est["urn"],
            "open_desks": len(self.open_desks()),
        }
        self.bus.send(pres, "*", "ANNOUNCE_WAIT", payload)
        if not self.staff["adaptive"]:
            return
        w = est["verification"]
        if w >= self.staff["w_open_s"]:
            self.quiet_reviews = 0
            self._open_one_desk(pres)
        elif w <= self.staff["w_close_s"]:
            self.quiet_reviews += 1
            if self.quiet_reviews >= self.staff["close_after_reviews"]:
                self.quiet_reviews = 0
                self._close_one_desk(pres)
        else:
            self.quiet_reviews = 0

    def _open_one_desk(self, pres) -> bool:
        if len(self.open_desks()) >= self.staff["max_open_desks"]:
            return False
        for d in self.m.verifiers:
            if not d.open and d.operator is not None and d.operator.available:
                self.bus.send(pres, d.operator, "OPEN_DESK", {"desk": d.index})
                return True
        return False

    def _close_one_desk(self, pres):
        open_ = self.open_desks()
        if len(open_) <= self.staff["min_open_desks"]:
            return
        d = open_[-1]
        if d.operator is not None:
            self.bus.send(pres, d.operator, "CLOSE_DESK", {"desk": d.index})

    def _on_open_desk(self, msg):
        d = self.m.verifiers[msg["payload"]["desk"]]
        if not d.open:
            d.open = True
            self.counts["desk_opens"] += 1

    def _on_close_desk(self, msg):
        d = self.m.verifiers[msg["payload"]["desk"]]
        if d.open and len(self.open_desks()) > self.staff["min_open_desks"]:
            d.open = False
            self.counts["desk_closes"] += 1
            if self.per_desk:
                self._reassign_lane(d)

    def _reassign_lane(self, desk):
        targets = self.open_desks()
        for v in self.lane_members(desk.index):
            tgt = min(targets, key=lambda x: (len(self.lane_members(x.index)), x.index))
            self.m._emit("jockey", v, from_desk=desk.index, to_desk=tgt.index, lost_place=False)
            v.lane = tgt.index

    def _emit_desk_changes(self):
        for d in self.m.verifiers:
            cur = (d.state, d.operator.official_id if d.operator else None)
            if self._desk_last.get(d.index) != cur:
                self._desk_last[d.index] = cur
                self.m._emit("desk_state", desk=d.index, state=cur[0], operator=cur[1])

    # -- recruitment (3.6)

    def _recruit(self):
        pres = self._president()
        t = self.m.clock
        self.recruit_attempts += 1
        self.next_recruit = t + 120
        vac = self.vacancies()
        q = self.m.queues["verification"]
        if pres is None or not vac or not q:
            return
        targets = list(q)[: len(vac)]
        self.bus.send(pres, targets, "RECRUIT_CALL", {"post": vac[0]})

    def _on_recruit_call(self, msg):
        for v in msg["to"]:
            if v not in self.m.queues["verification"] or not self.vacancies():
                continue
            ok = bool(self.m.rng_deliberation.random() < 0.2 + 0.7 * v.civic)
            v.history.append(
                {"t": self.m.clock, "rule": "V7", "outcome": "accept" if ok else "decline"}
            )
            if ok:
                self._recruit_voter(v)

    def _recruit_voter(self, v):
        m = self.m
        m.queues["verification"].remove(v)
        m.waits["verification"].append(m.clock - v.queued_at)
        v.vote = m.cast_vote(m.rng_deliberation)  # votes at once, in secret
        v.t["exit"] = m.clock
        v.state = A.FINALIZADO
        cv = 0.35
        skill = float(m.rng_officials.gamma(1 / cv**2, cv**2))
        k = sum(o.origin == "fila" for o in self.officials) + 1
        off = A.Official(m, len(self.officials) + 1, f"temporal_{k}", skill, "fila")
        off.state = A.LIBRE if self.station_state != "installing" else A.INSTALANDO
        self.officials.append(off)
        post = self.vacancies()[0]
        self.posts[post] = off
        off.role = post
        self.counts["recruitments"] += 1
        m._emit("recruit", v, official_id=off.official_id, post=post)
        m._emit("exit", v, outcome=A.VOTED)
        self._bind_operators()
        self._emit_official(off)
        self._try_open()

    # ------------------------------------------------------------------ voters' deliberation

    def _voters_tick(self, t):
        ag = self.ag
        check = ag["check_interval_s"]
        if not (
            ag["renege"]
            or ag["courtesy"]["enabled"]
            or ag["jockey"]["enabled"]
            or self.m.has_retry_pending()
        ):
            return
        m = self.m
        if ag["renege"] or ag["jockey"]["enabled"]:
            for stage, q in m.queues.items():
                for pos, v in list(enumerate(q)):
                    if (t + v.voter_id) % check:
                        continue
                    if ag["renege"] and self._renege(v, stage, pos):
                        continue
                    if ag["jockey"]["enabled"] and stage == "verification":
                        self._jockey(v)
        if ag["courtesy"]["enabled"]:
            q = m.queues["verification"]
            for pos in range(1, len(q)):
                v = q[pos]
                if (t + v.voter_id) % COURTESY_PERIOD_S or not v.priority:
                    continue
                ahead = q[pos - 1]
                if ahead.priority:
                    continue
                if m.rng_deliberation.random() < ahead.civic * ag["courtesy"]["y_max"]:
                    self.bus.send(ahead, v, "YIELD_OFFER")

    def _renege(self, v, stage, pos) -> bool:
        waited = self.m.clock - v.t.get("arrival", self.m.clock)
        remaining_patience = (
            v.patience_s * (1 + self.ag["stage_patience_gain"] * v.stages_completed) - waited
        )
        rest = {"verification": ("booth", "urn"), "booth": ("urn",), "urn": ()}[stage]
        w = self._w_hat(v, stage, pos) + sum(self.es[s] for s in rest)
        if w <= remaining_patience:
            return False
        v.history.append(
            {
                "t": self.m.clock,
                "rule": "V3",
                "inputs": {
                    "wait_est_s": round(w),
                    "remaining_patience_s": round(remaining_patience),
                },
                "outcome": "renege",
            }
        )
        self.counts["reneges"] += 1
        m = self.m
        m._emit("renege", v, estimate_s=round(w), patience_s=round(remaining_patience))
        m.queues[stage].remove(v)
        m.waits[stage].append(m.clock - v.queued_at)
        v.lane = None
        self._leave(v, "renege")
        return True

    def leave_after_balk(self, v):
        self._leave(v, "balk", fresh=True)

    def _leave(self, v, reason, fresh=False):
        """After a balk or renege: maybe retry later (V6), else abandon for good."""
        m, r = self.m, self.ag["retry"]
        remaining_min = m.config.open_duration_min - m.clock / 60
        if (
            r["enabled"]
            and v.retries_left > 0
            and remaining_min > r["cutoff_min_before_close"]
            and m.rng_deliberation.random() < r["p_retry"]
        ):
            v.retries_left -= 1
            back = m.clock + max(60, round(float(m.rng_deliberation.gamma(3.0, 10.0)) * 60))
            v.state = A.FUERA_REINTENTO
            m.schedule_retry(v, back)
            self.counts["retries"] += 1
            m._emit("retry_leave", v)
            return
        v.t["exit"] = m.clock
        v.state = A.ABANDONO
        m._emit("abandon", v, reason=reason)

    def _jockey(self, v):
        j = self.ag["jockey"]
        if v.lane is None or self.m.clock - v.queued_at < j["min_wait_s"]:
            return
        lanes = self.lane_members(v.lane)
        pos = lanes.index(v)
        best = None
        for d in self.open_desks():
            if d.index == v.lane:
                continue
            n = len(self.lane_members(d.index))
            if pos - n >= j["delta"] and (best is None or n < best[0]):
                best = (n, d.index)
        if best is None or self.m.rng_deliberation.random() >= j["p_switch"]:
            return
        old, v.lane = v.lane, best[1]
        q = self.m.queues["verification"]
        q.remove(v)
        q.append(v)  # a switch loses the place
        v.queued_at = self.m.clock
        self.counts["jockeys"] += 1
        self.m._emit("jockey", v, from_desk=old, to_desk=best[1], lost_place=True)
        v.history.append(
            {
                "t": self.m.clock,
                "rule": "V5",
                "inputs": {"position": pos, "target_len": best[0]},
                "outcome": "switch",
            }
        )

    def _on_yield_offer(self, msg):
        yielder, prio = msg["from"], msg["to"]
        q = self.m.queues["verification"]
        if yielder not in q or prio not in q:
            return
        accept = bool(self.m.rng_deliberation.random() >= self.ag["courtesy"]["decline_p"])
        self.bus.send(prio, yielder, "YIELD_ACCEPT" if accept else "YIELD_DECLINE")

    def _on_yield_accept(self, msg):
        prio, yielder = msg["from"], msg["to"]
        q = self.m.queues["verification"]
        if yielder not in q or prio not in q:
            return
        i, j = q.index(yielder), q.index(prio)
        if j != i + 1:
            return  # no longer adjacent
        if self.per_desk and yielder.lane != prio.lane:
            return
        q[i], q[j] = prio, yielder
        yielder.queued_at, prio.queued_at = prio.queued_at, yielder.queued_at
        self.counts["yields"] += 1
        self.m._emit("yield", from_voter=yielder.voter_id, to_voter=prio.voter_id)
        yielder.history.append({"t": self.m.clock, "rule": "V4", "outcome": "yielded"})

    def _log(self, agent, rule, inputs, outcome):
        agent.history.append(
            {"t": self.m.clock, "rule": rule, "inputs": inputs, "outcome": outcome}
        )

    def _on_announce(self, msg):
        p = msg["payload"]
        self.bus.board = {k: p[k] for k in self.bus.board}
        self.bus.board_t = self.m.clock

    # ------------------------------------------------------------------ earthquake hooks

    def on_quake(self, severity="strong"):
        if not self.on:
            return
        pres = self._president()
        if pres is not None:
            self.bus.send(pres, "*", "EVACUATE", {"severity": severity})
        for o in self.officials:
            if o.present:
                self._set_state(o, A.EVACUADO)

    def on_reopen(self):
        if not self.on:
            return
        t = self.m.clock
        for o in self.officials:
            if o.state == A.EVACUADO:
                delay = max(1, round(float(self.m.rng_officials.exponential(30.0))))
                self.pending_quake_return[o.official_id] = t + delay
        pres = self._president()
        if pres is not None:
            self.bus.send(pres, "*", "REOPEN", {"severity": "strong"})

    # ------------------------------------------------------------------ read side

    def snapshot(self) -> dict:
        m = self.m
        desks = []
        for d in m.verifiers:
            desks.append(
                {
                    "index": d.index,
                    "state": d.state,
                    "operator": d.operator.official_id if d.operator else None,
                    "lane": [v.voter_id for v in self.lane_members(d.index)]
                    if self.per_desk
                    else [],
                }
            )
        return {
            "station_state": self.station_state,
            "officials": [
                {
                    "id": o.official_id,
                    "role": o.role,
                    "state": o.state,
                    "post": o.post,
                    "fatigue": round(o.fatigue, 4),
                    "origin": o.origin,
                }
                for o in self.officials
            ],
            "desks": desks,
            "notice_board": self.bus.board_view(),
            "incidents": [],
        }

    def agent_view(self, kind, ident):
        if kind == "official":
            for o in self.officials:
                if o.official_id == ident:
                    return {
                        "kind": "official",
                        "id": ident,
                        "role": o.role,
                        "state": o.state,
                        "post": o.post,
                        "origin": o.origin,
                        "attributes": {"skill": round(o.skill, 3), "fatigue": round(o.fatigue, 4)},
                        "stats": {"breaks": o.breaks, "messages_sent": o.messages_sent},
                        "decisions": list(o.history),
                    }
            return None
        for v in self.m.voters:
            if v.voter_id == ident:
                return {
                    "kind": "voter",
                    "id": ident,
                    "state": v.state,
                    "attributes": {
                        **v.flags(),
                        "patience_s": round(v.patience_s),
                        "civic": round(v.civic, 3),
                        "retries_left": v.retries_left,
                        "lane": v.lane,
                    },
                    "decisions": list(v.history),
                }
        return None

    def summary(self) -> dict:
        return {
            **{
                k: self.counts[k]
                for k in (
                    "balks",
                    "reneges",
                    "retries",
                    "yields",
                    "jockeys",
                    "recruitments",
                    "breaks",
                    "desk_opens",
                    "desk_closes",
                )
            },
            "messages_by_kind": dict(self.bus.counts),
            "messages": sum(self.bus.counts.values()),
            "officials": [
                {
                    "id": o.official_id,
                    "role": o.role,
                    "busy_fraction": o.busy_ticks / max(1, self.m.clock),
                    "fatigue": round(o.fatigue, 4),
                    "breaks": o.breaks,
                    "messages_sent": o.messages_sent,
                }
                for o in self.officials
            ],
        }
