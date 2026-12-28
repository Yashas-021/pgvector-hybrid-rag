import os
import time
from pathlib import Path
import psycopg2
from psycopg2.extras import RealDictCursor
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv

# Load environment variables from .env.local (local dev) or system env (Streamlit Cloud)
load_dotenv(".env.local")
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def get_connection():
    """Creates a PostgreSQL connection with pgvector registered."""
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL not found. Check your .env.local file.")
    conn = psycopg2.connect(DATABASE_URL)
    register_vector(conn)
    return conn


def get_hybrid_sql() -> str:
    """Reads sql/03_hybrid_search.sql, strips comments, and maps $1..$4 to named placeholders."""
    raw_lines = (SQL_DIR / "03_hybrid_search.sql").read_text(encoding="utf-8").splitlines()
    clean_sql = "\n".join(line for line in raw_lines if not line.strip().startswith("--"))
    return (
        clean_sql.replace("$1", "%(query_text)s")
        .replace("$2::vector", "%(query_embedding)s::vector")
        .replace("$3", "%(rrf_k)s")
        .replace("$4", "%(top_k)s")
    )

def run_hybrid_search(query_text: str, query_embedding: list[float], rrf_k: int = 60, top_k: int = 5):
    """Executes the Hybrid RRF SQL query and returns results + execution time in ms."""
    sql = get_hybrid_sql()
    params = {
        "query_text": query_text,
        "query_embedding": query_embedding,
        "rrf_k": rrf_k,
        "top_k": top_k,
    }

    conn = get_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            start_time = time.perf_counter()
            cur.execute(sql, params)
            rows = cur.fetchall()
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return rows, elapsed_ms
    finally:
        conn.close()

def run_explain_analyze(query_text: str, query_embedding: list[float], disable_index: bool = False):
    """Runs EXPLAIN ANALYZE on the hybrid search query to prove HNSW + GIN index performance."""
    sql = "EXPLAIN (ANALYZE, BUFFERS) " + get_hybrid_sql()
    params = {
        "query_text": query_text,
        "query_embedding": query_embedding,
        "rrf_k": 60,
        "top_k": 5,
    }

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            if disable_index:
                cur.execute("SET LOCAL enable_indexscan = off;")
                cur.execute("SET LOCAL enable_bitmapscan = off;")
            cur.execute(sql, params)
            plan_lines = [row[0] for row in cur.fetchall()]
            return "\n".join(plan_lines)
    finally:
        conn.close()



def get_database_stats():
    """Fetches table row counts and index sizes for the live dashboard."""
    conn = get_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT 
                    (SELECT COUNT(*) FROM documents) AS total_docs,
                    (SELECT COUNT(*) FROM document_chunks) AS total_chunks,
                    pg_size_pretty(pg_total_relation_size('document_chunks')) AS table_size;
            """)
            return cur.fetchone()
    finally:
        conn.close()
