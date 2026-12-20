"""Simulate a bad report, a broken export, and a destructive source correction."""
import os
from pathlib import Path

from orlog.evidence import Claim, EvidenceLedger, Scope
from orlog.postgres import PostgresEvidence

PAYMENTS = Scope(tenant="demo-bank", entity="service:payments", attribute="restore_test")
JUNE = "2026-06-01T00:00:00Z"
STALE = Claim(scope=PAYMENTS, value="passed", citation="R1", as_of=JUNE, known_as_of=JUNE)
CURRENT = STALE.model_copy(update={"citation": "R2"})
RESTORE = "UPDATE public.drills SET visible = true WHERE tenant = 'demo-bank' AND id = 'R2'"
OVERWRITE = "UPDATE public.drills SET value = 'passed' WHERE tenant = 'demo-bank' AND id = 'R2'"


def demonstrate(writer, reader, path):
    import psycopg

    ledger = EvidenceLedger(path)
    provider = PostgresEvidence(reader)
    with psycopg.connect(writer, autocommit=True) as db:
        partial = ledger.capture(provider, STALE)
        db.execute(RESTORE)
        stale = ledger.capture(provider, STALE)
        before = ledger.capture(provider, CURRENT)
        print("Original receipt", before.snapshot_id)
        db.execute(OVERWRITE)
        after = ledger.capture(provider, CURRENT)
    replayed = EvidenceLedger(path).replay(PAYMENTS.tenant, before.snapshot_id)
    return {"partial": partial.decision, "stale": stale.decision, "original": before.decision,
            "fresh": after.decision, "offline": replayed.decision}


if __name__ == "__main__":
    results = demonstrate(os.environ["DEMO_WRITER"], os.environ["DEMO_READER"], Path("/ledger/recovery.jsonl"))
    for label, decision in results.items():
        print(label, decision.status, decision.reason)
    actual = [decision.reason for decision in results.values()]
    if actual != ["INCOMPLETE_HISTORY", "EXPIRED", "UNSUPPORTED", "SUPPORTED", "UNSUPPORTED"]:
        raise RuntimeError("Unexpected recovery evidence decisions")
