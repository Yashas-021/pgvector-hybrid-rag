from fastembed import TextEmbedding
from pypdf import PdfReader
from psycopg2.extras import execute_values
from app.db import get_connection

# Load lightweight 384-dim embedding model (cached locally after first run)
_embed_model = None


def get_embedding_model() -> TextEmbedding:
    global _embed_model
    if _embed_model is None:
        _embed_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return _embed_model


def embed_text(texts: list[str]) -> list[list[float]]:
    """Converts a list of strings into 384-dimensional float vectors."""
    model = get_embedding_model()
    return [vec.tolist() for vec in model.embed(texts)]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Splits text into overlapping word-aware chunks for better RAG retrieval."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def extract_text_from_pdf(uploaded_file) -> str:
    """Extracts plain text from a Streamlit uploaded PDF file."""
    reader = PdfReader(uploaded_file)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def ingest_document(title: str, content: str, category: str = "General", source_type: str = "Text") -> int:
    """Chunks text, generates embeddings, and inserts into PostgreSQL atomically."""
    chunks = chunk_text(content)
    if not chunks:
        raise ValueError("Document contains no readable text.")

    embeddings = embed_text(chunks)

    conn = get_connection()
    try:
        with conn:  # Atomic transaction: rolls back automatically if any step fails
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (title, category, source_type)
                    VALUES (%s, %s, %s)
                    RETURNING id;
                    """,
                    (title, category, source_type),
                )
                doc_id = cur.fetchone()[0]

                rows = [
                    (doc_id, idx, chunk, emb)
                    for idx, (chunk, emb) in enumerate(zip(chunks, embeddings))
                ]
                execute_values(
                    cur,
                    """
                    INSERT INTO document_chunks (document_id, chunk_index, content, embedding)
                    VALUES %s;
                    """,
                    rows,
                )
        return len(chunks)
    finally:
        conn.close()


def seed_sample_data():
    """Populates the database with sample SDE & AI engineering docs if empty."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents;")
            if cur.fetchone()[0] > 0:
                return  # Already seeded
    finally:
        conn.close()

    samples = [
        (
            "PostgreSQL Query Optimization & Indexing Guide",
            "Database Engineering",
            "B-Tree indexes are ideal for equality and range queries on high-cardinality columns. However, for full-text search on tsvector columns, a Generalized Inverted Index (GIN) maps every lexeme to its matching row IDs, turning slow sequential scans into sub-millisecond lookups. When working with high-dimensional AI embeddings in pgvector, Hierarchical Navigable Small World (HNSW) graphs provide fast approximate nearest neighbor search using cosine distance (<=>) without scanning every vector.",
        ),
        (
            "API Rate Limiting & Throttling Architecture",
            "System Design",
            "To protect backend microservices from traffic spikes and denial-of-service events, API gateways enforce throttling quotas using the Token Bucket or Sliding Window Counter algorithms. If a client exceeds 100 requests per minute, the gateway returns HTTP 429 Too Many Requests along with a Retry-After header. Enterprise clients can reset or increase their rate limit tier via the developer portal.",
        ),
        (
            "Retrieval-Augmented Generation (RAG) Best Practices",
            "AI Engineering",
            "Pure semantic vector search excels at capturing conceptual synonyms, such as matching 'throttling quota' to 'rate limit'. However, dense embeddings often struggle with exact error codes like ERR_CONNECTION_REFUSED or specific SKU numbers. Hybrid Search solves this by combining BM25/tsvector keyword retrieval with pgvector cosine similarity and merging both ranked lists via Reciprocal Rank Fusion (RRF).",
        ),
        (
            "ACID Transactions & Concurrency Control in FinTech",
            "Backend Engineering",
            "Financial ledgers require strict Atomicity, Consistency, Isolation, and Durability (ACID). To prevent race conditions and double-spending during concurrent wallet withdrawals, engineers use pessimistic row-level locking via SELECT ... FOR UPDATE or elevate transaction isolation to SERIALIZABLE. Every balance mutation should be recorded in an immutable double-entry audit table.",
        ),
    ]

    for title, category, text in samples:
        ingest_document(title=title, content=text, category=category, source_type="Seed Data")


if __name__ == "__main__":
    print("Seeding sample documents into Neon PostgreSQL...")
    seed_sample_data()
    print("Done! Sample documents and 384-dim embeddings are live in Neon.")
