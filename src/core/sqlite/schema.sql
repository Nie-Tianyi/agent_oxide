-- The rowid preserves creation order independently of UUID and title.
CREATE TABLE sessions (
    position INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL UNIQUE,
    title TEXT,
    origin TEXT NOT NULL,
    last_seq INTEGER NOT NULL CHECK (last_seq > 0)
) STRICT;

CREATE TABLE batches (
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    batch_id TEXT NOT NULL,
    first_seq INTEGER NOT NULL CHECK (first_seq > 0),
    last_seq INTEGER NOT NULL CHECK (last_seq >= first_seq),
    schema_version INTEGER NOT NULL,
    PRIMARY KEY (session_id, batch_id),
    UNIQUE (session_id, last_seq)
) STRICT, WITHOUT ROWID;

-- Batch boundaries are inclusive ranges in this clustered primary key.
CREATE TABLE records (
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    seq INTEGER NOT NULL CHECK (seq > 0),
    run_id TEXT,
    body BLOB NOT NULL,
    PRIMARY KEY (session_id, seq)
) STRICT, WITHOUT ROWID;
CREATE INDEX records_by_run ON records(session_id, run_id, seq);
PRAGMA application_id = 0x414F5844; -- AOXD
PRAGMA user_version = 1;
