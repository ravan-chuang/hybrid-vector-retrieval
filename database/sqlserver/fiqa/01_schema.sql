SET XACT_ABORT ON;
GO

IF DB_ID(N'HybridRetrievalFiQA') IS NULL
BEGIN
    CREATE DATABASE HybridRetrievalFiQA;
END;
GO

USE HybridRetrievalFiQA;
GO

-- ==========================================
-- Users
-- ==========================================

IF OBJECT_ID(N'dbo.users', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.users (
        user_id BIGINT IDENTITY(1,1) PRIMARY KEY,
        username NVARCHAR(50) NOT NULL UNIQUE,
        email NVARCHAR(255) UNIQUE,
        created_at DATETIME2 NOT NULL
            DEFAULT SYSUTCDATETIME()
    );
END;
GO

-- ==========================================
-- Documents
-- ==========================================

IF OBJECT_ID(N'dbo.documents', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.documents (
        document_id BIGINT IDENTITY(1,1) PRIMARY KEY,
        title NVARCHAR(500) NOT NULL,
        author NVARCHAR(255),
        source NVARCHAR(500),
        publication_year INT,
        created_at DATETIME2 NOT NULL
            DEFAULT SYSUTCDATETIME()
    );
END;
GO

-- ==========================================
-- Document Chunks
-- ==========================================

IF OBJECT_ID(N'dbo.document_chunks', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.document_chunks (
        chunk_id BIGINT IDENTITY(1,1) PRIMARY KEY,
        document_id BIGINT NOT NULL,
        chunk_index INT NOT NULL,
        content NVARCHAR(MAX) NOT NULL,
        embedding VECTOR(384),
        created_at DATETIME2 NOT NULL
            DEFAULT SYSUTCDATETIME(),

        CONSTRAINT fk_chunk_document
            FOREIGN KEY (document_id)
            REFERENCES dbo.documents(document_id)
            ON DELETE CASCADE,

        CONSTRAINT uq_document_chunk
            UNIQUE (document_id, chunk_index)
    );
END;
GO

-- ==========================================
-- Tags
-- ==========================================

IF OBJECT_ID(N'dbo.tags', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.tags (
        tag_id BIGINT IDENTITY(1,1) PRIMARY KEY,
        name NVARCHAR(100) NOT NULL UNIQUE
    );
END;
GO

-- ==========================================
-- Document Tags
-- ==========================================

IF OBJECT_ID(N'dbo.document_tags', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.document_tags (
        document_id BIGINT NOT NULL,
        tag_id BIGINT NOT NULL,

        CONSTRAINT pk_document_tags
            PRIMARY KEY (document_id, tag_id),

        CONSTRAINT fk_document_tags_document
            FOREIGN KEY (document_id)
            REFERENCES dbo.documents(document_id)
            ON DELETE CASCADE,

        CONSTRAINT fk_document_tags_tag
            FOREIGN KEY (tag_id)
            REFERENCES dbo.tags(tag_id)
            ON DELETE CASCADE
    );
END;
GO

-- ==========================================
-- Search History
-- ==========================================

IF OBJECT_ID(N'dbo.search_history', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.search_history (
        search_id BIGINT IDENTITY(1,1) PRIMARY KEY,
        user_id BIGINT NULL,
        query_text NVARCHAR(MAX) NOT NULL,
        search_type VARCHAR(20) NOT NULL,
        result_count INT,
        latency_ms FLOAT,
        created_at DATETIME2 NOT NULL
            DEFAULT SYSUTCDATETIME(),

        CONSTRAINT fk_search_history_user
            FOREIGN KEY (user_id)
            REFERENCES dbo.users(user_id)
            ON DELETE SET NULL,

        CONSTRAINT search_history_search_type_check
            CHECK (
                search_type IN (
                    'keyword',
                    'vector',
                    'hybrid',
                    'rerank'
                )
            )
    );
END;
GO

-- ==========================================
-- Application Indexes
-- ==========================================

IF NOT EXISTS (
    SELECT 1
    FROM sys.indexes
    WHERE name = N'idx_document_chunks_document_id'
      AND object_id = OBJECT_ID(N'dbo.document_chunks')
)
BEGIN
    CREATE INDEX idx_document_chunks_document_id
    ON dbo.document_chunks(document_id);
END;
GO

IF NOT EXISTS (
    SELECT 1
    FROM sys.indexes
    WHERE name = N'idx_search_history_created_at'
      AND object_id = OBJECT_ID(N'dbo.search_history')
)
BEGIN
    CREATE INDEX idx_search_history_created_at
    ON dbo.search_history(created_at DESC);
END;
GO

PRINT 'SQL Server schema initialization completed.';
GO
