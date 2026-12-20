-- Only for a fresh demo database. The inventory represents a separate source feed.
CREATE SCHEMA orlog_source;
CREATE TABLE orlog_source.coverage (
    tenant text, entity text, attribute text, complete_through timestamptz NOT NULL,
    PRIMARY KEY (tenant, entity, attribute)
);
CREATE TABLE orlog_source.inventory (
    tenant text, entity text, attribute text, id text, recorded_at timestamptz NOT NULL,
    PRIMARY KEY (tenant, entity, attribute, id)
);
CREATE TABLE public.drills (
    tenant text, entity text, attribute text, id text, value text NOT NULL,
    effective_at timestamptz NOT NULL, recorded_at timestamptz NOT NULL,
    visible boolean NOT NULL DEFAULT true, PRIMARY KEY (tenant, entity, attribute, id)
);
CREATE VIEW orlog_source.revisions AS
    SELECT tenant, entity, attribute, id, value, effective_at, recorded_at FROM public.drills WHERE visible;

INSERT INTO orlog_source.coverage VALUES
    ('demo-bank','service:payments','restore_test','2026-07-01 00:00Z');
INSERT INTO orlog_source.inventory VALUES
    ('demo-bank','service:payments','restore_test','R1','2026-01-01 00:00Z'),
    ('demo-bank','service:payments','restore_test','R2','2026-05-01 00:00Z'),
    ('demo-bank','service:payments','restore_test','R4','2026-07-01 00:00Z');
INSERT INTO public.drills VALUES
    ('demo-bank','service:payments','restore_test','R1','passed','2026-01-01 00:00Z','2026-01-01 00:00Z',true),
    ('demo-bank','service:payments','restore_test','R2','failed','2026-05-01 00:00Z','2026-05-01 00:00Z',false),
    ('demo-bank','service:cards','restore_test','R3','passed','2026-05-01 00:00Z','2026-05-01 00:00Z',true),
    ('demo-bank','service:payments','restore_test','R4','passed','2026-05-01 00:00Z','2026-07-01 00:00Z',true),
    ('another-bank','service:payments','restore_test','R2','passed','2026-05-01 00:00Z','2026-05-01 00:00Z',true);
