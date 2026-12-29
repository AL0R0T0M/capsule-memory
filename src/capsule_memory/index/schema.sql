-- Capsule memory index schema (Phase 5).
--
-- Nodes: capsule, chunk, nsi_entry, adapter.
-- Edges: SEQ_NEXT, SEQ_PREV, SEMANTIC_KNN, PROVENANCE, CHUNK_OF, IN_GROUP, AGENT_USES.
-- cache_status is ephemeral (owned by the RAM slice cache) and is deliberately NOT stored
-- here; only content_status and outcome are persisted.

CREATE TABLE IF NOT EXISTS capsules (
    capsule_id     TEXT PRIMARY KEY,
    session_id     TEXT NOT NULL,
    seq            INTEGER NOT NULL,
    timestamp      TEXT NOT NULL,
    content_hash   TEXT NOT NULL,
    tokenizer_id   TEXT NOT NULL,
    model_id       TEXT NOT NULL,
    nsi_version    TEXT NOT NULL,               -- JSON-encoded string or integer
    outcome        TEXT NOT NULL CHECK (outcome IN ('confirmed', 'inferred', 'unknown', 'failed', 'draft')),
    content_status TEXT NOT NULL CHECK (content_status IN ('active', 'stale', 'archived')),
    summary        TEXT NOT NULL DEFAULT '',
    file_path      TEXT,
    token_count    INTEGER NOT NULL DEFAULT 0,
    embedding      BLOB NOT NULL,               -- packed little-endian float32 vector
    embedding_model TEXT,                       -- 0.8.0: text embedder model_name (NULL = legacy/unknown)
    access_count   INTEGER NOT NULL DEFAULT 0,
    attention_ema  REAL NOT NULL DEFAULT 0.0,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    last_accessed_at TEXT NOT NULL,             -- GC TTL anchor; refreshed on access/restore
    adapter_ids    TEXT NOT NULL DEFAULT '[]',  -- Phase 3: applied LoRA stack (JSON, ordered)
    agent_id       TEXT,                        -- Phase 3: agent the answer was produced for
    UNIQUE (session_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_capsules_session_id ON capsules(session_id);
CREATE INDEX IF NOT EXISTS idx_capsules_session_seq ON capsules(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_capsules_seq ON capsules(seq);
CREATE INDEX IF NOT EXISTS idx_capsules_content_status ON capsules(content_status);
CREATE INDEX IF NOT EXISTS idx_capsules_outcome ON capsules(outcome);

-- embedding is nullable only for rows migrated from a Phase 1 database: the repository
-- backfills them from the capsule files on open; new rows always carry an embedding.
-- Phase 4: kv_checkpoint_path / kv_checkpoint_created_at link a chunk to its KV checkpoint
-- file (kv/<capsule_id>.<chunk_id>.kvpt). The capsule format itself is unchanged (v1,
-- CHUNK_TABLE has no checkpoint field); the index is the source of truth for the link.
CREATE TABLE IF NOT EXISTS chunks (
    capsule_id               TEXT NOT NULL REFERENCES capsules(capsule_id) ON DELETE CASCADE,
    chunk_id                 INTEGER NOT NULL,
    token_start              INTEGER NOT NULL,
    token_end                INTEGER NOT NULL,
    embedding                BLOB,
    embedding_model          TEXT,             -- 0.8.0: always 'hash' for the chunk/hash space
    kv_checkpoint_path       TEXT,
    kv_checkpoint_created_at TEXT,
    PRIMARY KEY (capsule_id, chunk_id),
    CHECK (token_end >= token_start)
);

CREATE INDEX IF NOT EXISTS idx_chunks_capsule ON chunks(capsule_id);

-- NSI (Phase 2): append-only dictionary versions. Every version is a full snapshot of
-- all entries; rows are only ever INSERTed, old versions are never modified or deleted.
CREATE TABLE IF NOT EXISTS nsi_versions (
    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    comment    TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS nsi_entries_versioned (
    version_id     INTEGER NOT NULL REFERENCES nsi_versions(version_id),
    entry_id       TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    aliases        TEXT NOT NULL,          -- JSON array of strings
    status         TEXT NOT NULL CHECK (status IN ('active', 'deprecated', 'merged', 'split')),
    entry_kind     TEXT NOT NULL DEFAULT 'group' CHECK (entry_kind IN ('group', 'agent')),
    merged_into_id TEXT,
    split_into_ids TEXT NOT NULL,          -- JSON array of strings
    created_at     TEXT NOT NULL,
    PRIMARY KEY (version_id, entry_id)
);

CREATE INDEX IF NOT EXISTS idx_nsi_entries_entry ON nsi_entries_versioned(entry_id, version_id);

-- Persisted LoRA adapters (Phase 3). Matrices live in the .adpt artifact (file_path);
-- this table mirrors metadata for fast listing/lookup. AGENT_USES edges (agent entry ->
-- adapter) are the source of truth for the agent-adapter link.
CREATE TABLE IF NOT EXISTS adapters (
    adapter_id       TEXT PRIMARY KEY,
    name             TEXT NOT NULL UNIQUE,
    role             TEXT NOT NULL,
    rank             INTEGER NOT NULL CHECK (rank > 0),
    alpha            REAL NOT NULL,
    d_model          INTEGER NOT NULL CHECK (d_model > 0),
    dtype            TEXT NOT NULL,
    target_modules   TEXT NOT NULL,               -- JSON array of strings
    file_path        TEXT,
    content_hash     TEXT NOT NULL,
    nsi_version      INTEGER NOT NULL,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    content_status   TEXT NOT NULL DEFAULT 'active'
                     CHECK (content_status IN ('active', 'stale', 'archived')),
    last_accessed_at TEXT NOT NULL,
    access_count     INTEGER NOT NULL DEFAULT 0,
    -- Phase 5: text-space embedding of adapter_embedding_text(name, role). Nullable only
    -- for rows migrated from a pre-Phase-5 database: the repository backfills/recomputes
    -- them from name + role on open (adapter ANN is always consistent with the embedder).
    embedding        BLOB,
    embedding_model  TEXT                        -- 0.8.0: text embedder model_name (NULL = legacy/unknown)
);

CREATE INDEX IF NOT EXISTS idx_adapters_content_status ON adapters(content_status);

-- Chunk nodes use "<capsule_id>#<chunk_id>" as their node id (see chunk_node_id()).
-- NSI entries use their entry_id as node id; adapters use their adapter_id as node id.
-- `ordinal` lets several edges of the same kind exist between the same pair of nodes
-- (e.g. PROVENANCE: one edge per (slice_range, reason) record from the capsule meta).
CREATE TABLE IF NOT EXISTS edges (
    src_id     TEXT NOT NULL,
    src_type   TEXT NOT NULL CHECK (src_type IN ('capsule', 'chunk', 'nsi_entry', 'adapter')),
    dst_id     TEXT NOT NULL,
    dst_type   TEXT NOT NULL CHECK (dst_type IN ('capsule', 'chunk', 'nsi_entry', 'adapter')),
    kind       TEXT NOT NULL CHECK (kind IN ('SEQ_NEXT', 'SEQ_PREV', 'SEMANTIC_KNN', 'PROVENANCE', 'CHUNK_OF', 'IN_GROUP', 'AGENT_USES')),
    ordinal    INTEGER NOT NULL DEFAULT 0 CHECK (ordinal >= 0),
    weight     REAL,
    metadata   TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (src_id, dst_id, kind, ordinal)
);

CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_id, kind);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_id, kind);
