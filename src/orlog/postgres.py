"""Optional PostgreSQL reader. A deployment maps its tables to three fixed views."""
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from psycopg import Connection

from orlog.evidence import LIMIT, Claim, EvidenceUnavailable, History, Revision

CONNECT_SECONDS = 5
SCOPE = "tenant = %s AND entity = %s AND attribute = %s"
COVERAGE = f"SELECT complete_through FROM orlog_source.coverage WHERE {SCOPE} LIMIT 2"
INVENTORY = f"""SELECT id, recorded_at FROM orlog_source.inventory WHERE {SCOPE}
                AND recorded_at <= %s ORDER BY id LIMIT %s"""
HISTORY = f"""SELECT id, value, effective_at, recorded_at FROM orlog_source.revisions
              WHERE {SCOPE} AND recorded_at <= %s ORDER BY id LIMIT %s"""


@dataclass
class PostgresEvidence:
    dsn: str = field(repr=False)

    def read(self, claim: Claim) -> History:
        try:
            import psycopg
        except ImportError as exc:
            raise EvidenceUnavailable("Install the postgres extra") from exc
        try:
            with psycopg.connect(self.dsn, connect_timeout=CONNECT_SECONDS) as conn:
                conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                conn.execute("SET LOCAL TIME ZONE 'UTC'")
                conn.execute("SET LOCAL search_path = pg_catalog")
                conn.execute("SET LOCAL statement_timeout = '5s'")
                return read_history(conn, claim)
        except (psycopg.Error, ValueError, OverflowError) as exc:
            raise EvidenceUnavailable("Cannot obtain a valid source snapshot") from exc


def read_history(conn: "Connection", claim: Claim) -> History:
    scope = claim.scope
    key = (scope.tenant, scope.entity, scope.attribute)
    coverage = conn.execute(COVERAGE, key).fetchall()
    if len(coverage) != 1:
        raise EvidenceUnavailable("Missing or ambiguous source watermark")
    params = (*key, claim.known_as_of, LIMIT + 1)
    inventory = conn.execute(INVENTORY, params).fetchall()
    records = conn.execute(HISTORY, params).fetchall()
    rows = tuple(Revision(id=i, value=v, effective=e, recorded=r) for i, v, e, r in records)
    return History(scope=scope, through=coverage[0][0], expected=tuple(i for i, _ in inventory),
                   rows=rows, inventory=tuple(inventory))
