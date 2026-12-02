USE HybridRetrievalFiQA;
GO

CREATE OR ALTER VIEW dbo.v_document_summary
AS
SELECT
    d.document_id,
    d.title,
    d.author,
    d.source,
    d.publication_year,
    d.created_at,
    COUNT(c.chunk_id) AS chunk_count
FROM dbo.documents AS d
LEFT JOIN dbo.document_chunks AS c
    ON d.document_id = c.document_id
GROUP BY
    d.document_id,
    d.title,
    d.author,
    d.source,
    d.publication_year,
    d.created_at;
GO

CREATE OR ALTER VIEW dbo.v_search_statistics
AS
SELECT
    search_type,
    COUNT(*) AS total_searches,
    AVG(latency_ms) AS avg_latency_ms,
    SUM(COALESCE(result_count, 0)) AS total_results
FROM dbo.search_history
GROUP BY search_type;
GO
