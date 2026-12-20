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
