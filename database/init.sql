-- Extensiones
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS unaccent;

-- Perfil de usuario
CREATE TABLE perfil_usuario (
    user_id          TEXT PRIMARY KEY,
    nombre           TEXT,
    idioma           TEXT DEFAULT 'es',
    profesion        TEXT,
    personalidad_agente TEXT,
    preferencias     JSONB DEFAULT '{}',
    created_at       TIMESTAMPTZ DEFAULT NOW(),
    updated_at       TIMESTAMPTZ DEFAULT NOW()
);

-- Sesiones
CREATE TABLE sesiones (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id       TEXT REFERENCES perfil_usuario(user_id) ON DELETE CASCADE,
    titulo        TEXT,
    created_at    TIMESTAMPTZ DEFAULT NOW(),
    last_activity TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_sesiones_user ON sesiones(user_id);

-- Mensajes
CREATE TABLE mensajes (
    id          BIGSERIAL PRIMARY KEY,
    session_id  UUID REFERENCES sesiones(id) ON DELETE CASCADE,
    role        VARCHAR(20) NOT NULL CHECK (role IN ('user','assistant','system','tool')),
    content     TEXT NOT NULL,
    embedding   VECTOR(768),
    metadata    JSONB DEFAULT '{}',
    fts_tokens  TSVECTOR,
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    updated_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE OR REPLACE FUNCTION mensajes_fts_trigger()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.fts_tokens := to_tsvector('spanish', COALESCE(NEW.content, ''));
    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_mensajes_fts
BEFORE INSERT OR UPDATE ON mensajes
FOR EACH ROW EXECUTE FUNCTION mensajes_fts_trigger();

CREATE INDEX idx_mensajes_embedding ON mensajes
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

CREATE INDEX idx_mensajes_fts       ON mensajes USING gin (fts_tokens);
CREATE INDEX idx_mensajes_session   ON mensajes(session_id);

-- Memoria semántica
CREATE TABLE memoria_semantica (
    id          BIGSERIAL PRIMARY KEY,
    user_id     TEXT REFERENCES perfil_usuario(user_id) ON DELETE CASCADE,
    hecho       TEXT NOT NULL,
    embedding   VECTOR(768),
    importancia SMALLINT DEFAULT 5 CHECK (importancia BETWEEN 1 AND 10),
    metadata    JSONB DEFAULT '{}',
    fts_tokens  TSVECTOR,
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    updated_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE OR REPLACE FUNCTION memoria_semantica_fts_trigger()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.fts_tokens := to_tsvector('spanish', COALESCE(NEW.hecho, ''));
    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_memoria_semantica_fts
BEFORE INSERT OR UPDATE ON memoria_semantica
FOR EACH ROW EXECUTE FUNCTION memoria_semantica_fts_trigger();

CREATE INDEX idx_memoria_semantica_embedding ON memoria_semantica
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

CREATE INDEX idx_memoria_semantica_fts    ON memoria_semantica USING gin (fts_tokens);
CREATE INDEX idx_memoria_semantica_user   ON memoria_semantica(user_id);

-- Memoria episódica
CREATE TABLE memoria_episodica (
    id          BIGSERIAL PRIMARY KEY,
    user_id     TEXT REFERENCES perfil_usuario(user_id) ON DELETE CASCADE,
    session_id  UUID REFERENCES sesiones(id) ON DELETE SET NULL,
    resumen     TEXT NOT NULL,
    embedding   VECTOR(768),
    importancia SMALLINT DEFAULT 5 CHECK (importancia BETWEEN 1 AND 10),
    metadata    JSONB DEFAULT '{}',
    fts_tokens  TSVECTOR,
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    updated_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE OR REPLACE FUNCTION memoria_episodica_fts_trigger()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.fts_tokens := to_tsvector('spanish', COALESCE(NEW.resumen, ''));
    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_memoria_episodica_fts
BEFORE INSERT OR UPDATE ON memoria_episodica
FOR EACH ROW EXECUTE FUNCTION memoria_episodica_fts_trigger();

CREATE INDEX idx_memoria_episodica_embedding ON memoria_episodica
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

CREATE INDEX idx_memoria_episodica_fts     ON memoria_episodica USING gin (fts_tokens);
CREATE INDEX idx_memoria_episodica_user    ON memoria_episodica(user_id);
CREATE INDEX idx_memoria_episodica_session ON memoria_episodica(session_id);

-- Recuerdos
CREATE TABLE recuerdos (
    id           BIGSERIAL PRIMARY KEY,
    user_id      TEXT REFERENCES perfil_usuario(user_id) ON DELETE CASCADE,
    contenido    TEXT NOT NULL,
    embedding    VECTOR(768),
    score        DOUBLE PRECISION DEFAULT 1.0,
    access_count INTEGER DEFAULT 0,
    last_access  TIMESTAMPTZ,
    metadata     JSONB DEFAULT '{}',
    fts_tokens   TSVECTOR,
    created_at   TIMESTAMPTZ DEFAULT NOW(),
    updated_at   TIMESTAMPTZ DEFAULT NOW()
);

CREATE OR REPLACE FUNCTION recuerdos_fts_trigger()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.fts_tokens := to_tsvector('spanish', COALESCE(NEW.contenido, ''));
    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_recuerdos_fts
BEFORE INSERT OR UPDATE ON recuerdos
FOR EACH ROW EXECUTE FUNCTION recuerdos_fts_trigger();

CREATE INDEX idx_recuerdos_embedding ON recuerdos
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

CREATE INDEX idx_recuerdos_fts   ON recuerdos USING gin (fts_tokens);
CREATE INDEX idx_recuerdos_user  ON recuerdos(user_id);
CREATE INDEX idx_recuerdos_score ON recuerdos(score DESC);

-- Documentos
CREATE TABLE documentos (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    titulo       TEXT NOT NULL,
    fuente       TEXT,
    categoria    TEXT,
    content_hash TEXT UNIQUE,
    metadata     JSONB DEFAULT '{}',
    created_at   TIMESTAMPTZ DEFAULT NOW(),
    updated_at   TIMESTAMPTZ DEFAULT NOW(),
    titulo_fts   TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('spanish', COALESCE(titulo, ''))
    ) STORED
);

CREATE INDEX idx_documentos_titulo_fts ON documentos USING gin (titulo_fts);
CREATE INDEX idx_documentos_categoria  ON documentos(categoria);

-- Knowledge chunks (documentos generales)
CREATE TABLE knowledge_chunks (
    id             BIGSERIAL PRIMARY KEY,
    document_id    UUID NOT NULL REFERENCES documentos(id) ON DELETE CASCADE,
    parent_chunk_id BIGINT REFERENCES knowledge_chunks(id) ON DELETE SET NULL,
    chunk_number   INTEGER NOT NULL,
    contenido      TEXT NOT NULL,
    embedding      VECTOR(768),
    metadata       JSONB DEFAULT '{}',
    fts_tokens     TSVECTOR,
    created_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE OR REPLACE FUNCTION knowledge_chunks_fts_trigger()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.fts_tokens := to_tsvector('spanish', COALESCE(NEW.contenido, ''));
    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_knowledge_chunks_fts
BEFORE INSERT OR UPDATE ON knowledge_chunks
FOR EACH ROW EXECUTE FUNCTION knowledge_chunks_fts_trigger();

CREATE INDEX idx_knowledge_chunks_embedding ON knowledge_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

CREATE INDEX idx_knowledge_chunks_fts      ON knowledge_chunks USING gin (fts_tokens);
CREATE INDEX idx_knowledge_chunks_document ON knowledge_chunks(document_id);
CREATE INDEX idx_knowledge_chunks_parent   ON knowledge_chunks(parent_chunk_id);
CREATE INDEX idx_knowledge_chunks_metadata ON knowledge_chunks USING gin (metadata);

-- Code chunks (código fuente indexado)
CREATE TABLE code_chunks (
    id           BIGSERIAL PRIMARY KEY,
    project_name TEXT,
    file_path    TEXT NOT NULL,
    file_hash    TEXT,
    language     TEXT,
    symbol_name  TEXT,
    content      TEXT NOT NULL,
    embedding    VECTOR(768),
    metadata     JSONB DEFAULT '{}',
    fts_tokens   TSVECTOR,
    created_at   TIMESTAMPTZ DEFAULT NOW(),
    updated_at   TIMESTAMPTZ DEFAULT NOW()
);

CREATE UNIQUE INDEX idx_code_chunks_unique
    ON code_chunks(project_name, file_path, COALESCE(symbol_name, ''))
    WHERE symbol_name IS NOT NULL;

CREATE OR REPLACE FUNCTION code_chunks_fts_trigger()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.fts_tokens := to_tsvector('simple', COALESCE(NEW.content, ''));
    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_code_chunks_fts
BEFORE INSERT OR UPDATE ON code_chunks
FOR EACH ROW EXECUTE FUNCTION code_chunks_fts_trigger();

CREATE INDEX idx_code_chunks_embedding ON code_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

CREATE INDEX idx_code_chunks_fts      ON code_chunks USING gin (fts_tokens);
CREATE INDEX idx_code_chunks_project  ON code_chunks(project_name);
CREATE INDEX idx_code_chunks_language ON code_chunks(language);
CREATE INDEX idx_code_chunks_metadata ON code_chunks USING gin (metadata);

-- Tool calls
CREATE TABLE tool_calls (
    id           BIGSERIAL PRIMARY KEY,
    session_id   UUID REFERENCES sesiones(id) ON DELETE SET NULL,
    message_id   BIGINT REFERENCES mensajes(id) ON DELETE SET NULL,
    tool_name    TEXT NOT NULL,
    input        JSONB,
    output       JSONB,
    success      BOOLEAN,
    execution_ms INTEGER,
    created_at   TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_tool_calls_session  ON tool_calls(session_id);
CREATE INDEX idx_tool_calls_message  ON tool_calls(message_id);
CREATE INDEX idx_tool_calls_tool     ON tool_calls(tool_name);

-- Tareas
CREATE TABLE tareas (
    id           BIGSERIAL PRIMARY KEY,
    user_id      TEXT REFERENCES perfil_usuario(user_id) ON DELETE CASCADE,
    titulo       TEXT NOT NULL,
    descripcion  TEXT,
    estado       TEXT DEFAULT 'pendiente'
        CHECK (estado IN ('pendiente','en_progreso','bloqueada','completada','cancelada')),
    prioridad    INTEGER DEFAULT 3 CHECK (prioridad BETWEEN 1 AND 5),
    metadata     JSONB DEFAULT '{}',
    created_at   TIMESTAMPTZ DEFAULT NOW(),
    updated_at   TIMESTAMPTZ DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

CREATE INDEX idx_tareas_user   ON tareas(user_id);
CREATE INDEX idx_tareas_estado ON tareas(estado);

-- Notas del agente
CREATE TABLE notas (
    id         BIGSERIAL PRIMARY KEY,
    user_id    TEXT REFERENCES perfil_usuario(user_id) ON DELETE CASCADE,
    titulo     TEXT,
    contenido  TEXT NOT NULL,
    embedding  VECTOR(768),
    metadata   JSONB DEFAULT '{}',
    fts_tokens TSVECTOR,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE OR REPLACE FUNCTION notas_fts_trigger()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.fts_tokens := to_tsvector('spanish', COALESCE(NEW.contenido, ''));
    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_notas_fts
BEFORE INSERT OR UPDATE ON notas
FOR EACH ROW EXECUTE FUNCTION notas_fts_trigger();

CREATE INDEX idx_notas_embedding ON notas
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

CREATE INDEX idx_notas_fts  ON notas USING gin (fts_tokens);
CREATE INDEX idx_notas_user ON notas(user_id);

-- Trigger genérico para updated_at (reutilizable)
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.updated_at := NOW();
    RETURN NEW;
END;
$$;

DO $$
DECLARE
    t TEXT;
BEGIN
    FOREACH t IN ARRAY ARRAY[
        'perfil_usuario',
        'sesiones',
        'mensajes',
        'memoria_semantica',
        'memoria_episodica',
        'recuerdos',
        'documentos',
        'code_chunks',
        'tareas',
        'notas'
    ]
    LOOP
        EXECUTE format(
            'CREATE TRIGGER trg_%s_updated_at
             BEFORE UPDATE ON %s
             FOR EACH ROW EXECUTE FUNCTION set_updated_at()',
            t, t
        );
    END LOOP;
END;
$$;

-- FIN DEL SCHEMA