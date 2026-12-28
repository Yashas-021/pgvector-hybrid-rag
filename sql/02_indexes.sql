-- 1. GIN Index: Makes keyword search (tsv) near-instant
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON document_chunks USING GIN (tsv);

-- 2. HNSW Index: Graph-based index for ultra-fast AI vector similarity search
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw ON document_chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- 3. B-Tree Index: Speeds up JOINs and filtering by document_id
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON document_chunks (document_id);