"""Message bus and notice board (specs/01 section 5).

Messages sent during tick ``t`` are handled at tick ``t + latency_ticks`` (phase 1 of the tick).
Payloads never carry a vote. A message is *logged* as a ``message`` event only when
``communication.enabled``; it is processed either way, so the model is identical with or without
the log.
"""

from collections import Counter


def ref(agent) -> dict | str:
    if agent == "*":
        return "*"
    if isinstance(agent, dict):  # a non-agent sender, e.g. {"kind": "booth", "id": 0}
        return agent
    kind = "official" if hasattr(agent, "official_id") else "voter"
    return {"kind": kind, "id": agent.official_id if kind == "official" else agent.voter_id}


class Bus:
    def __init__(self, model):
        self.model = model
        self.pending: list[tuple[int, dict]] = []
        self.counts: Counter = Counter()
        self.board = {"verification_s": None, "booth_s": None, "urn_s": None, "open_desks": None}
        self.board_t: int | None = None
        self.handlers: dict = {}

    def send(self, sender, receiver, kind, payload=None):
        m = self.model
        msg = {"from": sender, "to": receiver, "kind": kind, "payload": payload or {}}
        self.pending.append((m.clock + m.config.communication["latency_ticks"], msg))
        self.counts[kind] += 1
        if hasattr(sender, "messages_sent"):
            sender.messages_sent += 1
        if m.config.communication["enabled"]:
            to = receiver
            if isinstance(receiver, list):
                to = [ref(r) for r in receiver]
            else:
                to = ref(receiver)
            m._emit("message", **{"from": ref(sender)}, to=to, kind=kind, payload=msg["payload"])

    def deliver(self):
        if not self.pending:
            return
        now = self.model.clock
        due = [p for p in self.pending if p[0] <= now]
        if not due:
            return
        self.pending = [p for p in self.pending if p[0] > now]
        for _, msg in due:
            handler = self.handlers.get(msg["kind"])
            if handler:
                handler(msg)

    def board_view(self) -> dict:
        age = None if self.board_t is None else self.model.clock - self.board_t
        return {**self.board, "age_s": age}
