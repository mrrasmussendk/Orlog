"""Regression tests for the PostgreSQL evidence boundary."""
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest

from orlog.evidence import Claim, EvidenceLedger, History, Revision, Scope, evaluate


KEY = Scope(tenant="bank", entity="payments", attribute="restore_test")
MAY = datetime(2026, 5, 1, tzinfo=timezone.utc)
JUNE = datetime(2026, 6, 1, tzinfo=timezone.utc)
CLAIM = Claim(scope=KEY, citation="R2", value="failed", as_of=JUNE, known_as_of=JUNE)
ROW = Revision(id="R2", value="failed", effective=MAY, recorded=MAY)
HISTORY = History(scope=KEY, through=JUNE, expected=("R2",), rows=(ROW,), inventory=(("R2", MAY),))


@pytest.mark.parametrize("inventory", [(("R2", JUNE),), (("R1", MAY),), ()])
def test_inventory_must_bind_the_right_time_to_each_id(tmp_path, inventory):
    history = HISTORY.model_copy(update={"inventory": inventory})
    ledger = EvidenceLedger(tmp_path / "log")
    receipt = ledger.capture(Mock(read=Mock(return_value=history)), CLAIM)
    assert receipt.decision.reason == "INVENTORY_MISMATCH"
    assert ledger.replay(KEY.tenant, receipt.snapshot_id).history == history


def test_equal_instants_with_different_offsets_match():
    dated = HISTORY.model_copy(update={"inventory": (("R2", MAY.astimezone(timezone(timedelta(hours=2)))),)})
    assert evaluate(CLAIM, dated).status == "VERIFIED"


def test_foreign_provider_payload_never_reaches_disk(tmp_path):
    path = tmp_path / "ledger"
    other = KEY.model_copy(update={"tenant": "private-tenant"})
    history = HISTORY.model_copy(update={"scope": other})
    ledger = EvidenceLedger(path)
    receipt = ledger.capture(Mock(read=Mock(return_value=history)), CLAIM)
    assert receipt.decision.status == "ABSTAINED"
    assert ledger.replay(KEY.tenant, receipt.snapshot_id).history is None
    assert "private-tenant" not in path.read_text()


def test_stale_writer_cannot_break_the_next_link(tmp_path):
    from orlog.errors import StorageError

    path = tmp_path / "ledger"
    first, stale = EvidenceLedger(path), EvidenceLedger(path)
    source = Mock(read=Mock(return_value=HISTORY))
    receipt = first.capture(source, CLAIM)
    with pytest.raises(StorageError, match="stale"):
        stale.capture(source, CLAIM)
    assert first.replay(KEY.tenant, receipt.snapshot_id).decision == receipt.decision
    path.write_text(path.read_text().replace("failed", "passed"))
    with pytest.raises(StorageError, match="changed"):
        first.capture(source, CLAIM)


def test_legacy_receipt_cannot_return_foreign_rows(tmp_path):
    from orlog.errors import StorageError
    from orlog.evidence import SNAPSHOT, Snapshot
    from orlog.models.event import EventDraft
    from orlog.urd import _hash_of

    history = HISTORY.model_copy(update={"scope": KEY.model_copy(update={"entity": "cards"})})
    snapshot = Snapshot(claim=CLAIM, history=history, decision=evaluate(CLAIM, history))
    ledger = EvidenceLedger(tmp_path / "legacy")
    draft = EventDraft(occurred_at=JUNE, type=SNAPSHOT, actor="legacy", payload=snapshot.model_dump(mode="json"))
    with pytest.raises(StorageError, match="scope"):
        ledger.replay(KEY.tenant, _hash_of(ledger.log.append(draft)))


def test_offline_demo_reads_an_existing_ledger_without_writes(tmp_path, monkeypatch, capsys):
    from examples.recovery.demo import CURRENT, PAYMENTS, main
    from orlog.errors import StorageError

    path = tmp_path / "log"
    history = HISTORY.model_copy(update={"scope": PAYMENTS})
    receipt = EvidenceLedger(path).capture(Mock(read=Mock(return_value=history)), CURRENT)
    original = path.stat().st_mtime_ns
    monkeypatch.delenv("DEMO_READER", raising=False)
    monkeypatch.delenv("DEMO_WRITER", raising=False)
    args = ["--ledger", str(path), "--replay"]
    main([*args, receipt.snapshot_id])
    output = capsys.readouterr().out
    assert "Evidence R2 failed" in output and "Replay REJECTED UNSUPPORTED" in output
    with pytest.raises(StorageError):
        main([*args, "missing"])
    assert path.stat().st_mtime_ns == original
    path.unlink()
    with pytest.raises(SystemExit) as error:
        main([*args, receipt.snapshot_id])
    assert error.value.code == 2 and not path.exists()


def test_demo_fails_on_unexpected_outcomes():
    from examples.recovery.demo import report

    with pytest.raises(RuntimeError, match="Unexpected") as caught:
        report({})
    assert "decisions" in str(caught.value)


def test_ledger_created_between_first_read_and_touch(tmp_path, monkeypatch):
    from pathlib import Path

    path = tmp_path / "raced"
    existing = tmp_path / "existing"
    source = Mock(read=Mock(return_value=HISTORY))
    first = EvidenceLedger(existing).capture(source, CLAIM)
    touch = Path.touch

    def concurrent_create(target, *args, **kwargs):
        existing.rename(target)
        touch(target, *args, **kwargs)

    monkeypatch.setattr(Path, "touch", concurrent_create)
    ledger = EvidenceLedger(path)
    second = ledger.capture(source, CLAIM)
    assert ledger.replay(KEY.tenant, first.snapshot_id).decision == first.decision
    assert ledger.replay(KEY.tenant, second.snapshot_id).decision == second.decision
