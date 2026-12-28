import os
import pandas as pd
import streamlit as st
from groq import Groq
from dotenv import load_dotenv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


from app.db import (
    get_database_stats,
    get_hybrid_sql,
    run_explain_analyze,
    run_hybrid_search,
)
from app.ingest import (
    embed_text,
    extract_text_from_pdf,
    ingest_document,
    seed_sample_data,
)

load_dotenv(".env.local")
load_dotenv()

st.set_page_config(
    page_title="PostgreSQL pgvector Hybrid Search & RAG Engine",
    page_icon="🗄️",
    layout="wide",
)





# Ensure sample documents exist if database is empty
seed_sample_data()

def generate_rag_answer(query: str, chunks: list[dict]) -> str:
    """Uses Groq LLM to generate a cited answer strictly from retrieved SQL chunks."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "⚠️ `GROQ_API_KEY` not set. Showing raw SQL Hybrid Search results below."

    context = "\n\n".join(
        [f"[Source {i+1}: {c['document_title']}]\n{c['content']}" for i, c in enumerate(chunks)]
    )
    client = Groq(api_key=api_key)
    for model_name in ["llama-3.3-70b-versatile", "openai/gpt-oss-20b"]:
        try:
            chat = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a precise technical assistant. Answer the user's question using ONLY "
                            "the provided SQL database context. Cite sources as [Source 1], etc. "
                            "If the context does not contain the answer, say so clearly."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context}\n\nQuestion: {query}",
                    },
                ],
                temperature=0.2,
            )
            return chat.choices[0].message.content
        except Exception:
            continue
    return "⚠️ Could not reach Groq model. Showing retrieved PostgreSQL chunks below."

# --- Header & Live Database Telemetry ---
st.title("🗄️ PostgreSQL Hybrid Search & RAG Engine (`pgvector` + RRF)")
st.caption(
    "Combining Full-Text Keyword Search (`tsvector` + GIN) and Semantic Vector Search (`pgvector` + HNSW) "
    "inside a single PostgreSQL Reciprocal Rank Fusion (RRF) query."
)

try:
    stats = get_database_stats()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents Indexed", stats["total_docs"])
    col2.metric("Vector Chunks (384-d)", stats["total_chunks"])
    col3.metric("Postgres Table Size", stats["table_size"])
    col4.metric("Ranking Algorithm", "RRF (k=60)")
except Exception as e:
    st.error(f"Database connection error: {e}")

st.divider()

tab1, tab2, tab3 = st.tabs(
    ["🔍 Hybrid Search & SQL Inspector", "⚡ EXPLAIN ANALYZE Benchmark", "📄 Ingest Document / PDF"]
)

# --- TAB 1: HYBRID SEARCH ---
with tab1:
    sample_queries = [
        "How do I reset my API rate limit or throttling quota?",
        "How do GIN and HNSW indexes speed up PostgreSQL queries?",
        "How do financial ledgers prevent double-spending race conditions?",
        "Why is hybrid search better than pure vector search?",
    ]
    selected_sample = st.selectbox("Try a sample query (or type your own below):", ["Custom..."] + sample_queries)
    default_q = "" if selected_sample == "Custom..." else selected_sample

    query_text = st.text_input("Ask a question:", value=default_q, placeholder="e.g., How does HNSW indexing work?")
    col_k, col_btn = st.columns([1, 4])
    with col_k:
        top_k = st.slider("Top K Chunks", min_value=1, max_value=10, value=3)

    if st.button("Run Hybrid SQL Search", type="primary") and query_text.strip():
        with st.spinner("Generating 384-d query embedding & executing PostgreSQL RRF query..."):
            q_vec = embed_text([query_text])[0]
            results, db_ms = run_hybrid_search(query_text, q_vec, rrf_k=60, top_k=top_k)

        if not results:
            st.warning("No matching chunks found.")
        else:
            st.success(f"PostgreSQL Hybrid Query executed in **{db_ms} ms** | Retrieved **{len(results)}** ranked chunks")

            st.subheader("🤖 Grounded AI Response (Groq)")
            answer = generate_rag_answer(query_text, results)
            st.info(answer)

            st.subheader("📊 SQL Hybrid Ranking Breakdown (Keyword vs. Vector)")
            df = pd.DataFrame(results)[
                ["chunk_id", "document_title", "category", "keyword_rank", "semantic_rank", "similarity_score", "rrf_score"]
            ]
            st.dataframe(df, use_container_width=True)

            for i, row in enumerate(results, 1):
                with st.expander(f"Chunk #{i}: {row['document_title']} (RRF: {row['rrf_score']} | Cosine Sim: {row['similarity_score']})"):
                    st.write(row["content"])

    with st.expander("🛠️ View Executed PostgreSQL Hybrid Query (`sql/03_hybrid_search.sql`)"):
        st.code(get_hybrid_sql(), language="sql")

# --- TAB 2: EXPLAIN ANALYZE BENCHMARK ---
with tab2:
    st.subheader("Live PostgreSQL Query Planner (`EXPLAIN ANALYZE`)")
    st.write(
        "Compare how PostgreSQL executes the exact same Hybrid Search query with **HNSW + GIN Indexes Enabled** "
        "versus forcing a **Sequential Scan** (`enable_indexscan = off`)."
    )
    bench_query = st.text_input("Benchmark Query:", value="How do GIN and HNSW indexes speed up queries?")

    if st.button("Run Live EXPLAIN ANALYZE"):
        with st.spinner("Running PostgreSQL Query Planner..."):
            q_vec = embed_text([bench_query])[0]
            indexed_plan = run_explain_analyze(bench_query, q_vec, disable_index=False)
            seq_plan = run_explain_analyze(bench_query, q_vec, disable_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### ✅ With HNSW + GIN Indexes")
            st.code(indexed_plan, language="text")
        with c2:
            st.markdown("### 🐢 Without Indexes (Seq Scan)")
            st.code(seq_plan, language="text")

# --- TAB 3: INGEST DOCUMENT ---
with tab3:
    st.subheader("Add New Knowledge to PostgreSQL")
    doc_title = st.text_input("Document Title:", placeholder="e.g., Distributed Caching Notes")
    doc_category = st.selectbox("Category:", ["Database Engineering", "AI Engineering", "System Design", "Backend Engineering", "General"])
    upload_mode = st.radio("Input Type:", ["Paste Text", "Upload PDF"], horizontal=True)

    raw_text = ""
    if upload_mode == "Paste Text":
        raw_text = st.text_area("Paste content here:", height=180)
    else:
        pdf_file = st.file_uploader("Upload a PDF file", type=["pdf"])
        if pdf_file:
            raw_text = extract_text_from_pdf(pdf_file)
            st.caption(f"Extracted {len(raw_text.split())} words from PDF.")

    if st.button("Chunk, Embed & Insert into Neon PostgreSQL"):
        if not doc_title.strip() or not raw_text.strip():
            st.error("Please provide both a title and content.")
        else:
            with st.spinner("Chunking text, generating 384-d embeddings, and inserting into PostgreSQL..."):
                num_chunks = ingest_document(
                    title=doc_title.strip(),
                    content=raw_text.strip(),
                    category=doc_category,
                    source_type=upload_mode,
                )
            st.success(f"Inserted **{num_chunks}** chunks with vector embeddings and auto-generated `tsvector` tokens into Neon!")
            st.rerun()
