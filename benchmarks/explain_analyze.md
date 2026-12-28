# PostgreSQL Query Optimization Notes

This project includes a live **EXPLAIN ANALYZE** benchmark tab inside the Streamlit UI (`app/main.py`).

### Key Optimization Takeaways

1. **Vector Search (`pgvector`):** Without an index, PostgreSQL performs a `Seq Scan` computing cosine distance (`<=>`) across every row. Adding an **HNSW** index (`m = 16, ef_construction = 64`) switches the planner to an `Index Scan using idx_chunks_embedding_hnsw`.
2. **Keyword Search (`tsvector`):** Adding a **GIN** index (`idx_chunks_tsv`) switches full-text filtering (`@@`) from a `Seq Scan` to a `Bitmap Index Scan` / `Bitmap Heap Scan`.
