USE HybridRetrieval;
GO

SET XACT_ABORT ON;
SET NOCOUNT ON;

BEGIN TRY
    BEGIN TRANSACTION;

    DECLARE @document_id BIGINT;

    PRINT '=== CREATE ===';

    INSERT INTO dbo.documents (title, author, source, publication_year)
    VALUES (N'Original Title', N'Ravan', N'Course Demo', 2026);

    SET @document_id = SCOPE_IDENTITY();

    INSERT INTO dbo.document_chunks (
        document_id, chunk_index, content
    )
    VALUES (
        @document_id, 0, N'Hybrid retrieval database demonstration.'
    );

    PRINT '=== READ ===';

    SELECT document_id, title, author
    FROM dbo.documents
    WHERE document_id = @document_id;

    PRINT '=== UPDATE ===';

    UPDATE dbo.documents
    SET title = N'Updated Title'
    WHERE document_id = @document_id;

    SELECT document_id, title
    FROM dbo.documents
    WHERE document_id = @document_id;

    PRINT '=== VIEW ===';

    SELECT document_id, title, chunk_count
    FROM dbo.v_document_summary
    WHERE document_id = @document_id;

    PRINT '=== DELETE ===';

    DELETE FROM dbo.documents
    WHERE document_id = @document_id;

    SELECT COUNT(*) AS remaining_documents
    FROM dbo.documents
    WHERE document_id = @document_id;

    PRINT '=== TRIGGER AUDIT ===';

    SELECT operation, old_title, new_title
    FROM dbo.document_audit
    WHERE document_id = @document_id
    ORDER BY audit_id;

    ROLLBACK TRANSACTION;

    PRINT '=== TEST COMPLETE: ROLLED BACK ===';
END TRY
BEGIN CATCH
    IF @@TRANCOUNT > 0
        ROLLBACK TRANSACTION;

    THROW;
END CATCH;
GO
