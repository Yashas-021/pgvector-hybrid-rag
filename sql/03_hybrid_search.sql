-- Hybrid Search combining Full-Text Search (Keyword) + Vector Search (Semantic)
-- Ranked using Reciprocal Rank Fusion (RRF)
-- Parameters:
--   $1 = User search query text (e.g., 'how to optimize slow queries')
--   $2 = Query vector embedding (384 dimensions)
--   $3 = RRF smoothing constant (default 60)
--   $4 = Number of top results to return (default 5)

WITH keyword_search AS (
    SELECT 
        id,
        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', $1)) DESC) AS rank_ix
    FROM document_chunks
    WHERE tsv @@ plainto_tsquery('english', $1)
    LIMIT 20
),
semantic_search AS (
    SELECT 
        id,
        1 - (embedding <=> $2::vector) AS cosine_similarity,
        ROW_NUMBER() OVER (ORDER BY embedding <=> $2::vector ASC) AS rank_ix
    FROM document_chunks
    ORDER BY embedding <=> $2::vector ASC
    LIMIT 20
)
SELECT 
    dc.id AS chunk_id,
    d.title AS document_title,
    d.category,
    dc.content,
    COALESCE(k.rank_ix, 0) AS keyword_rank,
    COALESCE(s.rank_ix, 0) AS semantic_rank,
    ROUND(COALESCE(s.cosine_similarity, 0)::numeric, 4) AS similarity_score,
    ROUND((
        COALESCE(1.0 / ($3 + k.rank_ix), 0.0) +
        COALESCE(1.0 / ($3 + s.rank_ix), 0.0)
    )::numeric, 5) AS rrf_score
FROM document_chunks dc
JOIN documents d ON dc.document_id = d.id
LEFT JOIN keyword_search k ON dc.id = k.id
LEFT JOIN semantic_search s ON dc.id = s.id
WHERE k.id IS NOT NULL OR s.id IS NOT NULL
ORDER BY rrf_score DESC
LIMIT $4;