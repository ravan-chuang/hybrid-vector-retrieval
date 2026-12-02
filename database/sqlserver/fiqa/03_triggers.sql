USE HybridRetrievalFiQA;
GO

IF OBJECT_ID(N'dbo.document_audit', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.document_audit (
        audit_id BIGINT IDENTITY(1,1) PRIMARY KEY,
        document_id BIGINT NOT NULL,
        operation VARCHAR(10) NOT NULL,
        old_title NVARCHAR(500),
        new_title NVARCHAR(500),
        changed_at DATETIME2 NOT NULL
            DEFAULT SYSUTCDATETIME()
    );
END;
GO

CREATE OR ALTER TRIGGER dbo.trg_documents_audit
ON dbo.documents
AFTER INSERT, UPDATE, DELETE
AS
BEGIN
    SET NOCOUNT ON;

    INSERT INTO dbo.document_audit (
        document_id,
        operation,
        old_title,
        new_title
    )
    SELECT
        COALESCE(i.document_id, d.document_id),
        CASE
            WHEN d.document_id IS NULL THEN 'INSERT'
            WHEN i.document_id IS NULL THEN 'DELETE'
            ELSE 'UPDATE'
        END,
        d.title,
        i.title
    FROM inserted AS i
    FULL OUTER JOIN deleted AS d
        ON i.document_id = d.document_id;
END;
GO
