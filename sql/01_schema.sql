-- 1. Enable pgvector extension for vector similarity search
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Parent table for document metadata (3NF Normalization)
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    title VARCHAR(255) NOT NULL,
    category VARCHAR(100) DEFAULT 'General',
    source_type VARCHAR(50) DEFAULT 'Text',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 3. Child table storing text chunks, auto-generated keyword vectors, and AI embeddings
CREATE TABLE IF NOT EXISTS document_chunks (
    id SERIAL PRIMARY KEY,
    document_id INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    
    -- Automatically converts text into searchable English lexemes for Full-Text Search
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    
    -- 384-dimensional vector embedding (matches BAAI/bge-small-en-v1.5)
    embedding vector(384) NOT NULL,
    
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(document_id, chunk_index)
);
