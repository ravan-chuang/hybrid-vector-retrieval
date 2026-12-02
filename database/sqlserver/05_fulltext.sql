SET NOCOUNT ON;
GO

IF OBJECT_ID(N'dbo.document_chunks', N'U') IS NULL
BEGIN
    THROW 50001, 'dbo.document_chunks does not exist.', 1;
END;
GO

IF NOT EXISTS (
    SELECT 1
    FROM sys.fulltext_catalogs
    WHERE name = N'hybrid_retrieval_fts'
)
BEGIN
    CREATE FULLTEXT CATALOG hybrid_retrieval_fts;
END;
GO

DECLARE @pk_name SYSNAME;

SELECT @pk_name = i.name
FROM sys.indexes AS i
WHERE i.object_id = OBJECT_ID(N'dbo.document_chunks')
  AND i.is_primary_key = 1
  AND i.is_unique = 1;

IF @pk_name IS NULL
BEGIN
    THROW 50002, 'A unique primary key index is required.', 1;
END;

IF NOT EXISTS (
    SELECT 1
    FROM sys.fulltext_indexes
    WHERE object_id = OBJECT_ID(N'dbo.document_chunks')
)
BEGIN
    DECLARE @sql NVARCHAR(MAX);

    SET @sql = N'
        CREATE FULLTEXT INDEX
        ON dbo.document_chunks (
            content LANGUAGE 1033
        )
        KEY INDEX ' + QUOTENAME(@pk_name) + N'
        ON hybrid_retrieval_fts
        WITH CHANGE_TRACKING AUTO;
    ';

    EXEC sys.sp_executesql @sql;
END;
GO

SELECT
    OBJECT_NAME(object_id) AS table_name,
    is_enabled,
    change_tracking_state_desc
FROM sys.fulltext_indexes
WHERE object_id = OBJECT_ID(N'dbo.document_chunks');
GO
