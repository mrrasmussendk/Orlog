# Did the Payments recovery test pass?

A reporting agent says Payments passed its latest restore test. Its citation
is real. R1 was a January pass, but **R2 was a May failure**. A June reviewer
who sees only R1 could accept the wrong answer.

This DORA recovery report is a synthetic evidence exercise. It makes no legal
determination. The claim is structured, so the example needs no LLM.

## Run it

From the repository root with Docker Compose v2, run

```sh
docker compose -f compose.recovery.yaml up --build --exit-code-from report
```

The example creates a disposable PostgreSQL 16 database with no published
ports. The demo writer hides, restores and edits a synthetic row. Orlog reads
through a separate role with SELECT privileges. Its ledger lives in a separate
named volume. Use these credentials only in the isolated demo.

| Step | Evidence visible to the reader | Outcome |
|---|---|---|
| Partial export | The inventory expects R1 and R2. Only R1 arrives. | ABSTAINED · INCOMPLETE_HISTORY |
| Restored export | R2 supersedes the cited R1. | REJECTED · EXPIRED |
| Original claim about R2 | The agent says passed. R2 says failed. | REJECTED · UNSUPPORTED |
| Fresh check after an in-place edit | The source now says R2 passed. | VERIFIED · SUPPORTED |
| Offline replay of the original receipt | The saved R2 still says failed. | REJECTED · UNSUPPORTED |

The fresh check demonstrates a limitation. An ID inventory detects missing
records but cannot detect a changed value under the same ID. A new read can
agree with a bad edit. Retain the original receipt outside the ledger.

## Why a real citation is insufficient

```mermaid
sequenceDiagram
    participant A as Report owner
    participant O as Orlog
    participant P as PostgreSQL
    participant L as Evidence ledger
    A->>O: Payments passed, citing R1
    O->>P: Read watermark, inventory and versions together
    P-->>O: Expected R1 and R2, returned only R1
    O->>L: Append incomplete snapshot
    O-->>A: Abstain and request missing evidence
    A->>O: Recheck after the export is fixed
    O->>P: Read the full scoped history
    P-->>O: R1 passed, R2 failed
    O->>O: Heimdall checks the citation at June 1
    O->>L: Append decision and source records
    O-->>A: Reject expired R1
```

The cutoff is June 1, 2026 UTC. The query also excludes a July correction
effective in May, a Cards drill and another bank's R2. Filtering on recording
time happens before Heimdall constructs the effective-time windows.

## Reproduce the original decision without the source

```mermaid
sequenceDiagram
    participant P as PostgreSQL
    participant O as Orlog
    participant L as Evidence ledger
    participant R as Reviewer
    P-->>O: R2 failed
    O->>L: Append snapshot A
    O-->>R: Reject and return receipt A
    P-->>O: R2 overwritten to passed
    O->>L: Append snapshot B
    R->>O: Replay A with PostgreSQL offline
    O->>L: Check chain and receipt, load A
    L-->>O: Original records and verdict
    O-->>R: Recomputed decision still rejects
```

Copy the entire `sha256:...` value printed after `Original receipt`. Stop the
source and keep the volume. Supply the receipt when prompted.

```sh
docker compose -f compose.recovery.yaml down
read -r RECEIPT
docker compose -f compose.recovery.yaml run --rm --no-deps report python -c '
import sys
from pathlib import Path
from orlog.evidence import EvidenceLedger
saved = EvidenceLedger(Path("/ledger/recovery.jsonl")).replay("demo-bank", sys.argv[1])
print(saved.claim, saved.decision, saved.history)
' "$RECEIPT"
```

To remove the demo ledger when finished, run
`docker compose -f compose.recovery.yaml down -v`. Keep the volume if you want
to replay more receipts. Run `down` before repeating the scenario to start
with fresh source rows.

## Connect a real register

Install the optional driver with `python -m pip install '.[postgres]'` from the
checkout. Give the reader access to three tables or views under `orlog_source`.
Use the [demo schema](source.sql) as an example. The contract uses one key
per tenant, entity and attribute. Use stable lowercase service and attribute IDs.

| Relation | Additional columns | Responsibility |
|---|---|---|
| coverage | complete_through | One authoritative UTC watermark through which ingestion is complete |
| inventory | id, recorded_at | Independent list of all expected revision IDs and their original recording times |
| revisions | id, value, effective_at, recorded_at | Each factual revision and its two timestamps |

An upstream publisher should write the inventory from an independent register
or export manifest. Advance the watermark only after reconciling the feed.
Deriving inventory from the same incomplete view defeats the check. If both
sources omit R2, Orlog cannot infer its existence. Keep historical versions
and use a new ID for each correction.

```python
import os
from pathlib import Path
from orlog.evidence import Claim, EvidenceLedger, Scope
from orlog.postgres import PostgresEvidence

scope = Scope(tenant="demo-bank", entity="service:payments", attribute="restore_test")
claim = Claim(scope=scope, citation="R2", value="passed",
              as_of="2026-06-01T00:00:00Z", known_as_of="2026-06-01T00:00:00Z")
ledger = EvidenceLedger(Path("recovery.jsonl"))
receipt = ledger.capture(PostgresEvidence(os.environ["READER_DSN"]), claim)
print(receipt.snapshot_id, receipt.decision)
```

The provider uses parameterized queries in a single read-only, repeatable-read
transaction. It checks matching revision IDs, unique identities and time
windows, source freshness and a 1,000-row limit per key. A missing source,
stale watermark, conflicting revisions or oversized history cause abstention.
When complete history excludes the cited record, Heimdall returns NOT_FOUND.
The repository's regular memory and recall APIs remain unchanged.

**Storage boundary.** Use a dedicated ledger path, one writer and an authorized
tenant per deployment. Snapshots contain source values in plaintext. Restrict
access, minimize the exported fields and apply your storage and retention
controls. The API appends events and returns frozen models. The hash chain and
an independently retained receipt allow edit detection, including edits to the
last record. A filesystem administrator can still replace or erase the file.
Use externally protected storage where deletion prevention is required.
Replay re-evaluates the captured evidence and raises an error if its verdict
differs from the saved one. Preserve the software revision for audits.

## Tests

`python -m pytest tests/test_evidence.py` runs without PostgreSQL. With the
postgres and dev extras installed, set `ORLOG_TEST_POSTGRES` to a disposable
server DSN with CREATEDB, then run `python -m pytest tests/test_postgres.py`.
Each test creates and removes its own uniquely named database.
