-- Disposable Compose-only credentials.
CREATE ROLE evidence_reader LOGIN PASSWORD 'reader-demo';
GRANT USAGE ON SCHEMA orlog_source TO evidence_reader;
GRANT SELECT ON orlog_source.coverage, orlog_source.inventory, orlog_source.revisions TO evidence_reader;
ALTER ROLE evidence_reader SET default_transaction_read_only = on;

CREATE ROLE demo_writer LOGIN PASSWORD 'writer-demo';
GRANT SELECT (tenant, id), UPDATE (visible, value) ON public.drills TO demo_writer;
