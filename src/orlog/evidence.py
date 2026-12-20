"""Bounded point-in-time evidence for a single structured assertion.

The provider supplies an independent inventory, not just a list of matches.
The ledger owns capture time. Replay accepts a trusted receipt, never a source.
"""
from pathlib import Path
from typing import Literal, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from orlog.errors import StorageError
from orlog.heimdall import Heimdall, build_ground_truth
from orlog.huginn import Assertion
from orlog.models.event import Event, EventDraft
from orlog.urd import EventLog, _hash_of

LIMIT = 1000
SNAPSHOT = "x.evidence.snapshot.v1"


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


class Scope(Frozen):
    tenant: str = Field(min_length=1)
    entity: str = Field(pattern=r"^[a-z0-9:_-]+$")
    attribute: str = Field(pattern=r"^[a-z0-9_]+$")


class Claim(Frozen):
    scope: Scope
    value: str = Field(min_length=1)
    citation: str = Field(min_length=1)
    as_of: AwareDatetime
    known_as_of: AwareDatetime


class Revision(Frozen):
    id: str = Field(min_length=1)
    value: str = Field(min_length=1)
    effective: AwareDatetime
    recorded: AwareDatetime

    def event(self, scope: Scope) -> Event:
        payload = dict(entity=scope.entity, attribute=scope.attribute, value=self.value)
        return Event(id=self.id, occurred_at=self.effective, recorded_at=self.recorded,
                     actor="source", type="fact", payload=payload, prev_hash="")


class History(Frozen):
    scope: Scope
    through: AwareDatetime
    expected: tuple[str, ...]
    rows: tuple[Revision, ...]
    # Original v1 receipts contain only IDs. New PostgreSQL captures bind each
    # ID to its independently reported transaction time as well.
    inventory: tuple[tuple[str, AwareDatetime], ...] | None = None

    def dates_match(self) -> bool:
        if self.inventory is None:
            return True
        return sorted(self.inventory) == sorted((row.id, row.recorded) for row in self.rows)

    def incomplete(self, claim: Claim) -> str | None:
        if self.scope != claim.scope:
            return "WRONG_SCOPE"
        if self.through < claim.known_as_of:
            return "STALE_WATERMARK"
        if max(len(self.rows), len(self.expected)) > LIMIT:
            return "HISTORY_LIMIT"
        if not self.expected:
            return "NO_INVENTORY"
        ids = [row.id for row in self.rows]
        if sorted(ids) != sorted(self.expected):
            return "INCOMPLETE_HISTORY"
        windows = {(row.effective, row.recorded) for row in self.rows}
        if len(set(ids)) != len(ids) or len(windows) != len(ids):
            return "AMBIGUOUS_HISTORY"
        if any(not row.effective <= row.recorded <= claim.known_as_of for row in self.rows):
            return "INVALID_WINDOW"
        if not self.dates_match():
            return "INVENTORY_MISMATCH"
        return None


class EvidenceProvider(Protocol):
    def read(self, claim: Claim) -> History:
        """Read all versions known by the cutoff or raise EvidenceUnavailable."""
        ...


class EvidenceUnavailable(Exception):
    """The source cannot supply an authoritative read."""


class Decision(Frozen):
    status: Literal["VERIFIED", "REJECTED", "ABSTAINED"]
    reason: str


class Snapshot(Frozen):
    claim: Claim
    history: History | None
    decision: Decision


class Receipt(Frozen):
    snapshot_id: str
    decision: Decision


def evaluate(claim: Claim, history: History | None) -> Decision:
    reason = "SOURCE_UNAVAILABLE" if history is None else history.incomplete(claim)
    if reason:
        return Decision(status="ABSTAINED", reason=reason)
    truth = build_ground_truth([row.event(claim.scope) for row in history.rows])
    gate = Heimdall(truth, truth_version=claim.known_as_of.isoformat())
    assertion = Assertion(query_id=claim.citation, citations=[claim.citation], derived_by="external",
                          derived_at=claim.as_of, route="fresh",
                          claim=f"{claim.scope.entity}.{claim.scope.attribute} = {claim.value}")
    result = gate.verify(assertion, claim.as_of, checked_at=claim.known_as_of)
    if result.passed:
        return Decision(status="VERIFIED", reason="SUPPORTED")
    return Decision(status="REJECTED", reason=result.failures[0].code)


class EvidenceLedger:
    """One writer per ledger. Keep the returned snapshot ID outside the log."""

    def __init__(self, path: Path):
        self.log = EventLog(path)

    def capture(self, provider: EvidenceProvider, claim: Claim) -> Receipt:
        try:
            history = provider.read(claim)
            if history.scope != claim.scope:
                # A misrouted response must never enter the requesting tenant's log.
                raise EvidenceUnavailable("Provider returned a different scope")
        except EvidenceUnavailable:
            history = None
        decision = evaluate(claim, history)
        snapshot = Snapshot(claim=claim, history=history, decision=decision)
        draft = EventDraft(occurred_at=claim.known_as_of, actor="orlog.evidence",
                           type=SNAPSHOT, payload=snapshot.model_dump(mode="json"))
        if not self.log.verify_chain():
            raise StorageError("Snapshot chain is damaged")
        if not self.log.is_current():
            raise StorageError("Snapshot writer is stale or the last record changed")
        event = self.log.append(draft)
        return Receipt(snapshot_id=_hash_of(event), decision=decision)

    def replay(self, tenant: str, snapshot_id: str) -> Snapshot:
        if not self.log.verify_chain():
            raise StorageError("Snapshot chain is damaged")
        for event in self.log.read_all():
            if event.type != SNAPSHOT or _hash_of(event) != snapshot_id:
                continue
            snapshot = Snapshot.model_validate(event.payload)
            if snapshot.claim.scope.tenant != tenant:
                break
            if snapshot.history is not None and snapshot.history.scope != snapshot.claim.scope:
                raise StorageError("Snapshot source scope mismatch")
            if evaluate(snapshot.claim, snapshot.history) != snapshot.decision:
                raise StorageError("Snapshot verdict differs from replay")
            return snapshot
        raise StorageError("Snapshot missing or changed")
