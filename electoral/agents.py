"""Agents. State and outcome codes are stable identifiers meant for the frontend."""

from collections import deque

import mesa

# Voter states (SIMULATION_SPEC.md, 4.4)
EN_CAMINO = "EN_CAMINO"
ESPERANDO_VERIFICACION = "ESPERANDO_VERIFICACION"
VERIFICANDO = "VERIFICANDO"
ESPERANDO_MAMPARA = "ESPERANDO_MAMPARA"
EN_MAMPARA = "EN_MAMPARA"
ESPERANDO_URNA = "ESPERANDO_URNA"
EN_URNA = "EN_URNA"
FINALIZADO = "FINALIZADO"
ABANDONO = "ABANDONO"
DOCUMENTO_INVALIDO = "DOCUMENTO_INVALIDO"
EVACUADO = "EVACUADO"  # evacuated by the earthquake, will come back
FUERA_REINTENTO = "FUERA_REINTENTO"  # left after a balk/renege, will try again (specs/01 V6)
ABANDONO_SISMO = "ABANDONO_SISMO"  # evacuated and left for good (or came back and left)

TERMINAL = (FINALIZADO, ABANDONO, DOCUMENTO_INVALIDO, ABANDONO_SISMO)

# Outcomes (terminal states, in the spec's English vocabulary)
VOTED = "voted"
ABANDONED = "abandoned"
INVALID_DOCUMENT = "invalid_document"
ABANDONED_EARTHQUAKE = "abandoned_earthquake"
OUTCOME = {
    FINALIZADO: VOTED,
    ABANDONO: ABANDONED,
    DOCUMENTO_INVALIDO: INVALID_DOCUMENT,
    ABANDONO_SISMO: ABANDONED_EARTHQUAKE,
}

# States in which the voter is physically inside the station (evacuated by an earthquake)
# are exactly the keys of ZONE below.

# Where the frontend draws a voter: (zone, whether `index` is a queue position or a resource id)
ZONE = {
    ESPERANDO_VERIFICACION: "queue_verification",
    VERIFICANDO: "verifier",
    ESPERANDO_MAMPARA: "queue_booth",
    EN_MAMPARA: "booth",
    ESPERANDO_URNA: "queue_urn",
    EN_URNA: "urn",
}

# Priority attributes, highest priority first (5.2: senior, mobility, then 3 more criteria)
PRIORITY_ATTRIBUTES = ("is_senior", "mobility_limited", "is_pregnant", "has_infant", "is_official")


class Voter(mesa.Agent):
    def __init__(self, model, voter_id: int, arrival_tick: int, attrs: dict):
        super().__init__(model)
        self.voter_id = voter_id
        self.arrival_tick = arrival_tick  # scheduled (quantized) arrival instant
        self.is_senior = bool(attrs["is_senior"])
        self.mobility_limited = bool(attrs["mobility_limited"])
        self.is_pregnant = bool(attrs["is_pregnant"])
        self.has_infant = bool(attrs["has_infant"])
        self.is_official = bool(attrs["is_official"])
        self.doc_valid = bool(attrs["doc_valid"])
        self.tiebreak = attrs["tiebreak"]
        self.vote: int | None = None  # X_i: 1 = party A, 0 = party B. NEVER exposed by the API.
        self.state = EN_CAMINO
        self.slot: int | None = None  # server index while being served
        self.queued_at = 0  # tick at which the voter joined the queue they are in
        self.evacuated = False
        # autonomy attributes (specs/01 4.1); drawn from rng_voters_agency, never rng_attrs
        self.patience_s = 1500.0
        self.civic = 0.67
        self.retries_left = 0
        self.lane: int | None = None  # verification desk lane (agents.queue_discipline per_desk)
        self.history: deque = deque(maxlen=20)  # last decisions, for the inspector
        # timestamps (ticks): arrival, verif_start, verif_end, booth_start, booth_end,
        # urn_start, urn_end, exit
        self.t: dict[str, int] = {}

    @property
    def outcome(self) -> str | None:
        return OUTCOME.get(self.state)

    def priority_key(self):
        """Smaller sorts first: priority attributes (True first), then the tiebreak."""
        return (*(not getattr(self, a) for a in PRIORITY_ATTRIBUTES), self.tiebreak)

    @property
    def stages_completed(self) -> int:
        return sum(k in self.t for k in ("verif_end", "booth_end"))

    @property
    def priority(self) -> bool:
        return any(getattr(self, a) for a in PRIORITY_ATTRIBUTES)

    @property
    def time_in_station(self) -> int | None:
        return self.t["exit"] - self.t["arrival"] if "exit" in self.t else None

    def flags(self) -> dict:
        return {
            "senior": self.is_senior,
            "mobility_limited": self.mobility_limited,
            "pregnant": self.is_pregnant,
            "infant": self.has_infant,
            "official": self.is_official,
        }


class Server(mesa.Agent):
    """A verifier, booth or urn: idle or busy, visible and animatable in the frontend."""

    def __init__(self, model, kind: str, index: int):
        super().__init__(model)
        self.kind = kind  # "verifier" | "booth" | "urn"
        self.index = index
        self.voter: Voter | None = None
        self.blocked = False  # nominal-list stall (specs/02 RE3)
        self.open = True  # desks can be closed by adaptive staffing (specs/01 P3)
        self.operator = None  # Official operating this desk (verifiers, when officials enabled)
        self.busy_until = 0
        self.busy_ticks = 0
        self.open_ticks = 0  # sampled ticks in which the server was open (utilization base)

    @property
    def state(self) -> str:
        if self.voter is not None:
            return "busy"
        if not self.open:
            return "closed"
        if self.blocked:
            return "blocked"
        if self.operator is not None and not self.operator.available:
            return "away"
        return "idle"


# Official states (specs/01 3.2)
AUSENTE, LLEGANDO, INSTALANDO = "AUSENTE", "LLEGANDO", "INSTALANDO"
LIBRE, ATENDIENDO, DESCANSO = "LIBRE", "ATENDIENDO", "DESCANSO"
INCIDENTE = "INCIDENTE"
TRASLADO = "TRASLADO"
ESCRUTINIO, ACTA, ENTREGA, FIN = "ESCRUTINIO", "ACTA", "ENTREGA", "FIN"  # specs/04
BOARD_POSTS = ("presidente", "secretario", "escrutador_1", "escrutador_2")
ROLES = (*BOARD_POSTS, "suplente_1", "suplente_2", "suplente_3")


class Official(mesa.Agent):
    """A member of the mesa directiva (or an elector recruited from the queue)."""

    def __init__(self, model, official_id: int, role: str, skill: float, origin: str = "board"):
        super().__init__(model)
        self.official_id = official_id
        self.role = role
        self.base_role = role
        self.origin = origin  # board | suplente | fila
        self.skill = skill
        self.state = AUSENTE
        self.fatigue = 0.0
        self.arrives_at = 0
        self.break_until = 0
        self.next_check = 0
        self.busy_ticks = 0
        self.breaks = 0
        self.messages_sent = 0
        self.desk: int | None = None
        self.history: deque = deque(maxlen=20)

    @property
    def present(self) -> bool:
        return self.state not in (AUSENTE, LLEGANDO)

    @property
    def available(self) -> bool:
        """Can serve a desk right now."""
        return self.state in (LIBRE, ATENDIENDO)

    @property
    def post(self) -> dict:
        if self.state in (AUSENTE, LLEGANDO):
            return {"kind": "none"}
        if self.desk is not None:
            return {"kind": "desk", "index": self.desk}
        if self.role == "presidente":
            return {"kind": "coordination"}
        return {"kind": "none"}
