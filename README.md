# 🗄️ PostgreSQL Hybrid Search & RAG Engine (`pgvector` + RRF)

A production-grade **Retrieval-Augmented Generation (RAG) & Hybrid Search Engine** built directly on **PostgreSQL** using `pgvector` and native Full-Text Search (`tsvector`). Instead of maintaining a separate vector database, this project combines exact keyword matching and semantic vector similarity inside a single SQL query ranked via **Reciprocal Rank Fusion (RRF)**.

🔗 **Live Interactive Demo:** [Launch PostgreSQL Hybrid Search & RAG Engine](https://pgvector-hybrid-rag-6rf3btltpekbta9maudqhs.streamlit.app/)

---

## 🏗️ Architecture & Key Engineering Highlights

- **3NF Normalized Schema (`sql/01_schema.sql`):** Separates parent document metadata (`documents`) from text chunks and embeddings (`document_chunks`) with `ON DELETE CASCADE` referential integrity.
- **Auto-Generated Full-Text Search (`tsvector`):** Uses PostgreSQL `GENERATED ALWAYS AS (to_tsvector('english', content)) STORED` columns to automatically tokenize and stem text on insert.
- **Specialized Multi-Index Strategy (`sql/02_indexes.sql`):**
  - **HNSW Index (`vector_cosine_ops`):** Graph-based approximate nearest neighbor search for 384-dimensional embeddings (`BAAI/bge-small-en-v1.5`).
  - **GIN Index:** Generalized Inverted Index on `tsvector` for sub-millisecond lexeme lookups.
  - **B-Tree Index:** Foreign key indexing for fast relational joins.
- **SQL-Native Reciprocal Rank Fusion (`sql/03_hybrid_search.sql`):** Uses Common Table Expressions (CTEs) and Window Functions (`ROW_NUMBER()`) to merge keyword rankings and cosine similarity rankings (`<=>`) via RRF (`1 / (k + rank)`).
- **Live `EXPLAIN ANALYZE` Query Planner Inspector:** Interactive toggle in the UI to benchmark query execution plans with HNSW + GIN indexes enabled vs. sequential scans.

---

## 🛠️ Tech Stack

- **Database:** PostgreSQL (Serverless on Neon) + `pgvector`
- **Embeddings:** `BAAI/bge-small-en-v1.5` (384 dimensions via `fastembed`)
- **LLM Synthesis:** Groq API (`llama-3.3-70b-versatile`) for grounded, cited RAG responses
- **Frontend & Telemetry:** Python, Streamlit, `psycopg2`, Pandas

---

## 🚀 Running Locally

1. **Clone the repository:**

   ```bash
   git clone https://github.com
   cd pgvector-hybrid-rag
   ```

2. **Create and activate a virtual environment:**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Create a `.env.local` file in the root directory:

   ```env
   DATABASE_URL="your_neon_postgresql_connection_string"
   GROQ_API_KEY="your_groq_api_key"
   ```

5. **Initialize schema & seed sample data:**
   Run `sql/01_schema.sql` and `sql/02_indexes.sql` in your PostgreSQL database, then run:

   ```bash
   python -m app.ingest
   ```

6. **Launch the interactive UI:**
   ```bash
   python -m streamlit run app/main.py
   ```
