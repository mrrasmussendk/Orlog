"""Run against a disposable PostgreSQL database when ORLOG_TEST_POSTGRES is set."""
import os
from pathlib import Path
from uuid import uuid4

import pytest

from examples.recovery.demo import CURRENT, RESTORE, STALE, demonstrate
from orlog.evidence import EvidenceUnavailable
from orlog.postgres import PostgresEvidence

SCHEMA = Path(__file__).parents[1] / "examples/recovery/source.sql"


@pytest.fixture
def database():
    dsn = os.getenv("ORLOG_TEST_POSTGRES")
    if not dsn:
        pytest.skip("Set ORLOG_TEST_POSTGRES to a test server with CREATEDB")
    import psycopg
    from psycopg import sql

    name = "evidence_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            local = psycopg.conninfo.make_conninfo(dsn, dbname=name)
            with psycopg.connect(local) as conn:
                conn.execute(SCHEMA.read_text())
            yield local
        finally:
            admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))


def test_recovery_report(database, tmp_path):
    decisions = demonstrate(database, database, tmp_path / "ledger")
    assert [row.reason for row in decisions.values()] == [
        "INCOMPLETE_HISTORY", "EXPIRED", "UNSUPPORTED", "SUPPORTED", "UNSUPPORTED",
    ]
    assert decisions["partial"].status == "ABSTAINED"
    assert decisions["offline"] == decisions["original"]


def test_only_the_requested_scope_and_time(database):
    import psycopg

    reader = PostgresEvidence(database)
    with psycopg.connect(database, autocommit=True) as conn:
        conn.execute(RESTORE)
        assert [row.id for row in reader.read(CURRENT).rows] == ["R1", "R2"]
        conn.execute("DELETE FROM orlog_source.coverage")
        with pytest.raises(EvidenceUnavailable):
            reader.read(STALE)
        conn.execute("DROP VIEW orlog_source.revisions")
        conn.execute("DROP TABLE orlog_source.coverage")
        with pytest.raises(EvidenceUnavailable):
            reader.read(STALE)


def test_overflow_is_not_a_complete_prefix(database):
    import psycopg
    from orlog.evidence import LIMIT, evaluate

    with psycopg.connect(database) as db:
        db.execute("""INSERT INTO orlog_source.inventory
                      SELECT 'demo-bank', 'service:payments', 'restore_test', 'extra-' || n,
                             '2026-03-01 00:00Z' FROM generate_series(1, %s) AS n""", (LIMIT,))
    history = PostgresEvidence(database).read(CURRENT)
    assert len(history.expected) == LIMIT + 1
    assert evaluate(CURRENT, history).reason == "HISTORY_LIMIT"


def test_connection_credentials_are_private():
    reader = PostgresEvidence("postgresql://reader:password@example.invalid/db")
    assert "password" not in repr(reader)


def test_provider_enforces_read_only_consistent_utc_view(database):
    import psycopg

    with psycopg.connect(database) as db:
        db.execute(RESTORE)
        db.execute("""CREATE OR REPLACE VIEW orlog_source.revisions AS
            SELECT tenant, entity, attribute, id, value, effective_at, recorded_at FROM public.drills
            WHERE current_setting('transaction_read_only') = 'on'
              AND current_setting('transaction_isolation') = 'repeatable read'
              AND current_setting('TimeZone') = 'UTC'
              AND current_setting('search_path') = 'pg_catalog'""")
    history = PostgresEvidence(database).read(CURRENT)
    assert history.incomplete(CURRENT) is None
    assert sorted(history.inventory) == sorted((r.id, r.recorded) for r in history.rows)


def test_same_id_with_changed_recording_time_abstains(database, tmp_path):
    import psycopg
    from orlog.evidence import EvidenceLedger

    with psycopg.connect(database) as db:
        db.execute(RESTORE)
        db.execute("""UPDATE public.drills SET recorded_at = '2026-05-04 00:00Z'
                      WHERE tenant = 'demo-bank' AND id = 'R2'""")
    ledger = EvidenceLedger(tmp_path / "log")
    receipt = ledger.capture(PostgresEvidence(database), CURRENT)
    assert receipt.decision.reason == "INVENTORY_MISMATCH"
    assert ledger.replay(CURRENT.scope.tenant, receipt.snapshot_id).decision.status == "ABSTAINED"
