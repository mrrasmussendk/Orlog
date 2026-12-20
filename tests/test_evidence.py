"""Orlog must not verify a stale citation by inspecting only the cited row."""
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from orlog.errors import StorageError
from orlog.evidence import (
    LIMIT, Claim, EvidenceLedger, EvidenceUnavailable, History, Revision, Scope, evaluate,
)


def day(month):
    return datetime(2026, month, 1, tzinfo=timezone.utc)


KEY = Scope(tenant="bank", entity="service:payments", attribute="restore_test")
CLAIM = Claim(scope=KEY, citation="R1", value="passed", as_of=day(6), known_as_of=day(6))
FIRST = Revision(id="R1", value="passed", effective=day(1), recorded=day(1))
LAST = Revision(id="R2", value="failed", effective=day(5), recorded=day(5))
FULL = History(scope=KEY, through=day(6), expected=("R1", "R2"), rows=(LAST, FIRST))


@pytest.mark.parametrize("changes,reason", [
    (dict(scope=KEY.model_copy(update={"tenant": "other"})), "WRONG_SCOPE"),
    (dict(through=day(5)), "STALE_WATERMARK"),
    (dict(expected=()), "NO_INVENTORY"),
    (dict(rows=(FIRST,)), "INCOMPLETE_HISTORY"),
    (dict(expected=("R1", "R3")), "INCOMPLETE_HISTORY"),
    (dict(rows=(FIRST, FIRST), expected=("R1", "R1")), "AMBIGUOUS_HISTORY"),
    (dict(rows=(FIRST, FIRST.model_copy(update={"id": "R2"}))), "AMBIGUOUS_HISTORY"),
    (dict(rows=(FIRST, LAST.model_copy(update={"recorded": day(7)}))), "INVALID_WINDOW"),
    (dict(rows=(FIRST, LAST.model_copy(update={"recorded": day(4)}))), "INVALID_WINDOW"),
    (dict(rows=(FIRST,)*(LIMIT+1)), "HISTORY_LIMIT"),
])
def test_abstain_without_full_history(changes, reason):
    result = evaluate(CLAIM, FULL.model_copy(update=changes))
    assert (result.status, result.reason) == ("ABSTAINED", reason)


def test_cutoffs_and_bounds_are_inclusive():
    latest = LAST.model_copy(update={"recorded": day(6)})
    assert FULL.model_copy(update={"rows": (latest, FIRST)}).incomplete(CLAIM) is None
    assert FULL.model_copy(update={"expected": ("R1",)*LIMIT}).incomplete(CLAIM) == "INCOMPLETE_HISTORY"


@pytest.mark.parametrize("update,reason", [
    ({}, "EXPIRED"), (dict(citation="R3"), "NOT_FOUND"),
    (dict(citation="R2"), "UNSUPPORTED"), (dict(citation="R2", value="failed"), "SUPPORTED"),
    (dict(as_of=day(1)), "SUPPORTED"),
])
def test_heimdall_uses_effective_time(update, reason):
    result = evaluate(CLAIM.model_copy(update=update), FULL)
    assert result.reason == reason
    assert result.status == ("VERIFIED" if reason == "SUPPORTED" else "REJECTED")


def test_no_provider_needed_on_replay(tmp_path):
    path = tmp_path / "ledger"
    provider = Mock()
    provider.read.return_value = FULL
    receipt = EvidenceLedger(path).capture(provider, CLAIM)
    provider.read.side_effect = EvidenceUnavailable("credential details")
    ledger = EvidenceLedger(path)
    unavailable = ledger.capture(provider, CLAIM)
    assert unavailable.decision.reason == "SOURCE_UNAVAILABLE"
    assert ledger.replay("bank", unavailable.snapshot_id).history is None
    assert "credential details" not in path.read_text()
    snapshot = ledger.replay("bank", receipt.snapshot_id)
    assert snapshot.history == FULL
    assert snapshot.decision == receipt.decision
    assert provider.read.call_count == 2
    with pytest.raises(ValidationError):
        snapshot.history.rows[0].value = "passed"
    with pytest.raises(StorageError):
        ledger.replay("wrong", receipt.snapshot_id)


def test_receipt_detects_tail_edits_and_broken_chain(tmp_path):
    path = tmp_path / "ledger"
    ledger = EvidenceLedger(path)
    provider = Mock(read=Mock(return_value=FULL))
    first = ledger.capture(provider, CLAIM)
    second = ledger.capture(provider, CLAIM)
    assert first.snapshot_id != second.snapshot_id
    original = path.read_text()
    head, tail = original.splitlines(keepends=True)
    path.write_text(head + tail.replace("failed", "passed"))
    with pytest.raises(StorageError):
        ledger.replay("bank", second.snapshot_id)
    path.write_text(head.replace("failed", "passed") + tail)
    with pytest.raises(StorageError, match="chain"):
        ledger.replay("bank", first.snapshot_id)
    with pytest.raises(StorageError, match="chain"):
        ledger.capture(provider, CLAIM)


def test_replay_rechecks_decision(tmp_path, monkeypatch):
    ledger = EvidenceLedger(tmp_path / "ledger")
    receipt = ledger.capture(Mock(read=Mock(return_value=FULL)), CLAIM)
    monkeypatch.setattr("orlog.evidence.evaluate", Mock(return_value=evaluate(CLAIM, None)))
    with pytest.raises(StorageError, match="verdict"):
        ledger.replay("bank", receipt.snapshot_id)


def test_claim_preserves_one_canonical_key():
    key = Scope(tenant="bank", entity=" service:payments ", attribute="restore_test")
    assert key == KEY
    with pytest.raises(ValidationError):
        Scope(tenant="bank", entity="service:payments.status = passed", attribute="restore_test")
