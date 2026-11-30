"""After the vote (specs/04): closing, count (escrutinio), acta and PREP.

When voting ends, the whole post-vote timeline is drawn at once from two dedicated streams
(``rng_count`` and ``rng_prep``) and then played back tick by tick, so the draws never depend on
how the clock is stepped and an earthquake can simply shift the pending entries (a pause).
Only aggregates are ever revealed: the count produces tallies, never an individual vote.
"""

import math

import numpy as np

from . import agents as A

CASILLA_SHARE = 0.8  # digitized at the casilla (else at a CATD)
P_DETECT = 0.8  # PREP verification catches a transcription error
MAX_ATTEMPTS = 4
MAX_RECOUNTS = 4


class PostVote:
    def __init__(self, model):
        self.m = model
        self.timeline: list[tuple[int, int, dict]] = []
        self.done = False
        self.prep = {"stage": None, "attempt": 0}
        self.summary: dict = {}
        self._n = 0

    # ------------------------------------------------------------------ building

    def _at(self, tick: int, etype: str, /, **data):
        self._n += 1
        self.timeline.append((int(round(tick)), self._n, {"k": etype, **data}))

    def _gamma(self, rng, shape, mean_s):
        return float(rng.gamma(shape, mean_s / shape))

    def _scale(self) -> float:
        """Speed factor of the two escrutadores (skill and fatigue), 1.0 without officials."""
        ag = self.m.agency
        if not ag.on:
            return 1.0
        ops = [ag.posts[p] for p in ("escrutador_1", "escrutador_2") if ag.posts[p]]
        if not ops:
            return 1.0
        phi = ag.off["fatigue"]["phi"]
        return float(np.mean([o.skill * (1 + phi * o.fatigue) for o in ops]))

    def start(self):
        m, cfg = self.m, self.m.config
        rc, rp = m.rng_count, m.rng_prep
        pv = cfg.post_vote
        t0 = m.clock
        self.summary = {"closing_tick": t0}
        self._at(t0, "phase", phase="counting")
        self._at(t0, "closing_declared")
        self._at(t0, "officials", role_state=("count", A.ESCRUTINIO))

        # ---- counting (spec 3)
        ballots = sum(1 for v in m.voters if v.state == A.FINALIZADO)
        tally = m.tally()
        recon = self._gamma(rc, 4.0, 4 * 60)
        classify = float(
            rc.lognormal(math.log(4.0), 0.35, ballots).sum() / 2 * self._scale() if ballots else 0
        )
        first = recon + classify
        t = t0 + first
        recounts = 0
        if rc.random() < pv["p_discrepancy"]:
            while recounts < MAX_RECOUNTS:
                recounts += 1
                self._at(t, "recount", n=recounts, reason="discrepancy")
                t += 0.6 * first
                if rc.random() < 0.9:
                    break
        t_count = t
        self._at(
            t_count,
            "counting_done",
            ballots=ballots,
            recounts=recounts,
            **self._votes(tally),
        )
        self._at(t_count, "phase", phase="acta")
        self._at(t_count, "officials", role_state=("acta", A.ACTA))
        self.summary.update(
            ballots=ballots, recounts=recounts, count_s=round(t_count - t0), true=dict(tally)
        )

        # ---- acta (spec 4) with an optional transcription error
        acta = dict(tally)
        cells = [k for k in tally if k != "null"]
        error = rc.random() < pv["p_transcribe"]
        delta = 0
        if error:
            delta = int(rc.integers(1, 4)) * (1 if rc.random() < 0.5 else -1)
            cell = cells[int(rc.integers(len(cells)))]
            acta[cell] = max(0, acta[cell] + delta)
        detected = bool(error and rp.random() < P_DETECT)
        fill = self._gamma(rc, 3.0, 6 * 60)
        sign = float(rc.uniform(1, 3)) * 60
        t_signed = t_count + fill + sign
        self._at(t_signed, "acta_signed", **self._votes(acta))
        self._at(t_signed, "results_posted", **self._votes(acta))
        self.summary.update(acta=acta, acta_s=round(t_signed - t0))
        if error:
            self._at(t_signed, "acta_error", detected=detected, magnitude=abs(delta))
        package = float(rc.uniform(2, 5)) * 60
        self._at(t_signed, "phase", phase="prep")
        self._at(t_signed, "officials", role_state=("deliver", A.ENTREGA))
        self._at(t_signed + package, "officials", role_state=("all", A.FIN))
        self._at(t_signed, "message", kind="DELIVER_ACTA")

        # ---- PREP (spec 5)
        t = t_signed
        t = self._digitize(rp, t)
        t, attempts, failures, fallback = self._transmit(rp, t)
        reception = None
        t_cap = t
        for rep in range(2 if detected else 1):
            self._at(t_cap, "prep_stage", stage="capture", attempt=rep + 1)
            t_cap += self._gamma(rp, 3.0, 6 * 60)
            if reception is None:
                reception = t_cap
            self._at(t_cap, "prep_stage", stage="verify_publish", attempt=rep + 1)
            t_cap += self._gamma(rp, 3.0, 8 * 60)
        published = dict(tally) if (not error or detected) else dict(acta)
        t_pub = int(round(t_cap))
        parties = cfg.parties
        self._at(
            t_pub,
            "prep_published",
            tally=(
                {parties[0]: published["A"], parties[1]: published["B"]}
                if "null" not in published
                else published
            ),
            reception_s=round(reception - t0),
            publication_s=t_pub - t0,
        )
        self._at(t_pub, "phase", phase="done")
        self.summary.update(
            published=published,
            acta_error=error,
            acta_error_detected=detected,
            prep_attempts=attempts,
            prep_failures=failures,
            prep_fallback_catd=fallback,
            reception_s=round(reception - t0),
            prep_delay_s=t_pub - t0,
            done_tick=t_pub,
        )
        self.timeline.sort()

    @staticmethod
    def _votes(tally: dict) -> dict:
        """Event payload of a tally: the two-party keys of the baseline, or the party dict."""
        if "null" not in tally:  # the two-party tally has no null cell
            return {"votes_a": tally["A"], "votes_b": tally["B"]}
        return {"votes": dict(tally)}

    def _digitize(self, rp, t):
        at_casilla = rp.random() < CASILLA_SHARE
        self._at(
            t, "prep_stage", stage="digitize", attempt=1, route="casilla" if at_casilla else "catd"
        )
        t += self._gamma(rp, 2.0, 4 * 60)
        if not at_casilla:
            t += self._gamma(rp, 3.0, 25 * 60)  # transport to the CATD
        return t

    def _transmit(self, rp, t):
        p_fail = self.m.config.prep["p_prep_fail"]
        failures, fallback = 0, False
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._at(t, "prep_stage", stage="transmit", attempt=attempt)
            t += float(rp.lognormal(math.log(1.5 * 60), 0.5))
            if rp.random() >= p_fail:
                self._at(t, "message", kind="ACK")
                return t, attempt, failures, fallback
            failures += 1
            self._at(t, "prep_failure", attempt=attempt)
            t += float(rp.exponential(5 * 60))
        # four failures: fall back to the CATD route
        fallback = True
        t += self._gamma(rp, 3.0, 25 * 60)
        self._at(t, "prep_stage", stage="transmit", attempt=MAX_ATTEMPTS + 1, route="catd")
        t += float(rp.lognormal(math.log(1.5 * 60), 0.5))
        self._at(t, "message", kind="ACK")
        return t, MAX_ATTEMPTS + 1, failures, fallback

    # ------------------------------------------------------------------ playback

    def shift(self, delta: int):
        """An earthquake pauses the count/acta/PREP: every pending entry moves later."""
        self.timeline = [(t + delta, n, d) for t, n, d in self.timeline]

    def tick(self):
        m = self.m
        while self.timeline and self.timeline[0][0] <= m.clock:
            _, _, d = self.timeline.pop(0)
            self._apply(d)

    def _apply(self, d):
        m, k = self.m, d["k"]
        data = {x: v for x, v in d.items() if x != "k"}
        if k == "phase":
            m.phase = data["phase"]
            m._emit("phase", phase=m.phase)
            if m.phase == "prep":
                self.prep = {"stage": "digitize", "attempt": 1}
            if m.phase == "done":
                m.finished, m.running, self.done = True, False, True
        elif k == "officials":
            m.agency.set_post_vote_state(*data["role_state"])
        elif k == "message":
            self._message(data["kind"])
        elif k == "counting_done":
            m.tally_revealed = True
            m._emit("counting_done", **data)
        elif k == "prep_stage":
            self.prep = {"stage": data["stage"], "attempt": data["attempt"]}
            m._emit("prep_stage", **data)
        else:
            m._emit(k, **data)

    def _message(self, kind):
        ag = self.m.agency
        pres = ag.posts["presidente"] if ag.on else None
        if pres is None:
            return
        prep = {"kind": "prep", "id": 0}
        if kind == "DELIVER_ACTA":
            ag.bus.send(pres, prep, kind)
        else:
            ag.bus.send(prep, pres, kind)

    def metrics(self) -> dict:
        s = dict(self.summary)
        if not self.done:  # nothing beyond what is public so far
            for key in ("true", "published", "acta"):
                s.pop(key, None)
        return {"phase": self.m.phase, **s}
