import { useCallback, useEffect, useState } from 'react'
import { sqlserverApi } from '../../sqlserverApi'
import DocumentTags from './DocumentTags'

const PAGE_SIZE = 20

const EMPTY_FORM = {
  title: '',
  content: '',
  author: '',
  source: 'sqlserver_demo_v1',
  publication_year: '',
}

function normalizeForm(document) {
  return {
    title: document.title ?? '',
    content: document.content ?? '',
    author: document.author ?? '',
    source: document.source ?? '',
    publication_year: document.publication_year ?? '',
  }
}

function makePayload(form) {
  const title = form.title.trim()
  const content = form.content.trim()

  if (!title || !content) {
    throw new Error('Title and content are required.')
  }

  return {
    title,
    content,
    author: form.author.trim() || null,
    source: form.source.trim() || null,
    publication_year:
      form.publication_year === ''
        ? null
        : Number(form.publication_year),
  }
}

export default function DocumentsPage() {
  const [documents, setDocuments] = useState([])
  const [tagDocument, setTagDocument] = useState(null)
  const [offset, setOffset] = useState(0)
  const [hasNext, setHasNext] = useState(false)
  const [loading, setLoading] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [editingId, setEditingId] = useState(null)
  const [form, setForm] = useState(EMPTY_FORM)
  const [showForm, setShowForm] = useState(false)

  const loadDocuments = useCallback(async () => {
    setLoading(true)
    setError('')

    try {
      const rows = await sqlserverApi.listDocuments(
        PAGE_SIZE + 1,
        offset,
      )

      setHasNext(rows.length > PAGE_SIZE)
      setDocuments(rows.slice(0, PAGE_SIZE))
    } catch (err) {
      setDocuments([])
      setHasNext(false)
      setError(`Failed to load documents: ${err.message}`)
    } finally {
      setLoading(false)
    }
  }, [offset])

  useEffect(() => {
    let active = true

    async function initializeDocuments() {
      try {
        const rows = await sqlserverApi.listDocuments(
          PAGE_SIZE + 1,
          offset,
        )

        if (!active) return

        setHasNext(rows.length > PAGE_SIZE)
        setDocuments(rows.slice(0, PAGE_SIZE))
        setError('')
      } catch (err) {
        if (!active) return

        setDocuments([])
        setHasNext(false)
        setError(`Failed to load documents: ${err.message}`)
      } finally {
        if (active) setLoading(false)
      }
    }

    initializeDocuments()

    return () => {
      active = false
    }
  }, [offset])

  function startCreate() {
    setEditingId(null)
    setForm({ ...EMPTY_FORM })
    setShowForm(true)
    setError('')
    setNotice('')
  }

  function startEdit(document) {
    setEditingId(document.document_id)
    setForm(normalizeForm(document))
    setShowForm(true)
    setError('')
    setNotice('')
  }

  function cancelEdit() {
    setShowForm(false)
    setEditingId(null)
  }

  async function handleSubmit(event) {
    event.preventDefault()
    if (saving) return

    setSaving(true)
    setError('')
    setNotice('')

    try {
      const payload = makePayload(form)

      if (editingId === null) {
        await sqlserverApi.createDocument(payload)
        setNotice('Document created successfully.')
      } else {
        await sqlserverApi.updateDocument(editingId, payload)
        setNotice('Document updated successfully.')
      }

      setShowForm(false)
      setEditingId(null)

      if (offset !== 0) {
        setOffset(0)
      } else {
        await loadDocuments()
      }
    } catch (err) {
      setError(`Save failed: ${err.message}`)
    } finally {
      setSaving(false)
    }
  }

  async function handleDelete(document) {
    const confirmed = window.confirm(
      `Delete document #${document.document_id}: "${document.title}"?\n\n` +
      'This also deletes its associated chunks and tags.',
    )

    if (!confirmed) return

    setError('')
    setNotice('')

    try {
      await sqlserverApi.deleteDocument(document.document_id)
      setNotice(`Document #${document.document_id} deleted.`)

      if (documents.length === 1 && offset > 0) {
        setOffset(Math.max(0, offset - PAGE_SIZE))
      } else {
        await loadDocuments()
      }
    } catch (err) {
      setError(`Delete failed: ${err.message}`)
    }
  }

  return (
    <section className="panel documents-panel">
      <div className="section-heading">
        <div>
          <span className="eyebrow">DOCUMENT MANAGEMENT</span>
          <h3>Documents</h3>
          <p>Create, update, and delete SQL Server documents.</p>
        </div>

        <button
          type="button"
          className="document-primary-button"
          onClick={startCreate}
        >
          + New Document
        </button>
      </div>

      {error && <div className="error-banner" role="alert">{error}</div>}

      {error.startsWith('Failed to load documents:') && (
        <button
          type="button"
          className="document-retry-button"
          onClick={loadDocuments}
          disabled={loading}
        >
          Retry Loading
        </button>
      )}

      {notice && <div className="document-notice">{notice}</div>}

      {showForm && (
        <form className="document-form" onSubmit={handleSubmit}>
          <h4>
            {editingId === null
              ? 'Create Document'
              : `Edit Document #${editingId}`}
          </h4>

          <label>
            Title *
            <input
              required
              maxLength={500}
              value={form.title}
              onChange={(event) =>
                setForm({ ...form, title: event.target.value })
              }
            />
          </label>

          <label>
            Content *
            <textarea
              required
              rows={6}
              value={form.content}
              onChange={(event) =>
                setForm({ ...form, content: event.target.value })
              }
            />
          </label>

          <div className="document-form-grid">
            <label>
              Author
              <input
                maxLength={255}
                value={form.author}
                onChange={(event) =>
                  setForm({ ...form, author: event.target.value })
                }
              />
            </label>

            <label>
              Source
              <input
                maxLength={500}
                value={form.source}
                onChange={(event) =>
                  setForm({ ...form, source: event.target.value })
                }
              />
            </label>

            <label>
              Publication Year
              <input
                type="number"
                min="0"
                max="2100"
                value={form.publication_year}
                onChange={(event) =>
                  setForm({
                    ...form,
                    publication_year: event.target.value,
                  })
                }
              />
            </label>
          </div>

          <div className="document-actions">
            <button
              type="submit"
              className="document-primary-button"
              disabled={saving}
            >
              {saving ? 'Saving…' : 'Save Document'}
            </button>

            <button
              type="button"
              onClick={cancelEdit}
              disabled={saving}
            >
              Cancel
            </button>
          </div>
        </form>
      )}

      {tagDocument && (
        <div className="document-tags-container">
          <div className="document-tags-toolbar">
            <button
              type="button"
              onClick={() => setTagDocument(null)}
            >
              Close Tags
            </button>
          </div>

          <DocumentTags
            key={tagDocument.document_id}
            documentId={tagDocument.document_id}
            documentTitle={tagDocument.title}
          />
        </div>
      )}

      <div className="document-table-wrapper">
        <table className="document-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Title</th>
              <th>Source</th>
              <th>Year</th>
              <th>Actions</th>
            </tr>
          </thead>

          <tbody>
            {documents.map((document) => (
              <tr key={document.document_id}>
                <td>{document.document_id}</td>
                <td>
                  <strong>{document.title}</strong>
                  <p>
                    {document.content.length > 120
                      ? `${document.content.slice(0, 120)}…`
                      : document.content}
                  </p>
                </td>
                <td>{document.source || '—'}</td>
                <td>{document.publication_year ?? '—'}</td>
                <td>
                  <div className="document-actions">
                    <button
                      type="button"
                      onClick={() => setTagDocument(document)}
                    >
                      Manage Tags
                    </button>

                    <button
                      type="button"
                      onClick={() => startEdit(document)}
                    >
                      Edit
                    </button>

                    <button
                      type="button"
                      className="document-delete-button"
                      onClick={() => handleDelete(document)}
                    >
                      Delete
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {!loading && !error && documents.length === 0 && (
        <p className="empty-state">No documents on this page.</p>
      )}

      <div className="document-pagination">
        <button
          type="button"
          disabled={loading || offset === 0}
          onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
        >
          Previous
        </button>

        <span>Page {Math.floor(offset / PAGE_SIZE) + 1}</span>

        <button
          type="button"
          disabled={loading || !hasNext}
          onClick={() => setOffset(offset + PAGE_SIZE)}
        >
          Next
        </button>

        <button
          type="button"
          disabled={loading}
          onClick={loadDocuments}
        >
          Refresh
        </button>
      </div>

      {loading && <p className="empty-state">Loading documents…</p>}
    </section>
  )
}
