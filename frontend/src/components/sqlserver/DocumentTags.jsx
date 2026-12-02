import { useEffect, useState } from 'react'
import { sqlserverApi } from '../../sqlserverApi'

export default function DocumentTags({ documentId, documentTitle }) {
  const [tags, setTags] = useState([])
  const [name, setName] = useState('')
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  useEffect(() => {
    let active = true

    setLoading(true)
    setError('')
    setNotice('')
    setTags([])
    setName('')

    sqlserverApi.listDocumentTags(documentId)
      .then((rows) => {
        if (active) setTags(rows)
      })
      .catch((err) => {
        if (active) setError(err.message)
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [documentId])

  async function refreshTags() {
    const rows = await sqlserverApi.listDocumentTags(documentId)
    setTags(rows)
  }

  async function handleAdd(event) {
    event.preventDefault()

    const cleanName = name.trim()

    if (!cleanName || saving) return

    if (cleanName.length > 100) {
      setError('Tag name must be at most 100 characters.')
      return
    }

    setSaving(true)
    setError('')
    setNotice('')

    try {
      await sqlserverApi.addDocumentTag(documentId, cleanName)
      await refreshTags()

      setName('')
      setNotice(`Tag "${cleanName}" added.`)
    } catch (err) {
      setError(`Failed to add tag: ${err.message}`)
    } finally {
      setSaving(false)
    }
  }

  async function handleRemove(tag) {
    if (saving) return

    setSaving(true)
    setError('')
    setNotice('')

    try {
      await sqlserverApi.removeDocumentTag(
        documentId,
        tag.tag_id,
      )

      await refreshTags()

      setNotice(`Tag "${tag.name}" removed.`)
    } catch (err) {
      setError(`Failed to remove tag: ${err.message}`)
    } finally {
      setSaving(false)
    }
  }

  return (
    <section className="document-tags-panel">
      <div className="document-tags-heading">
        <div>
          <span className="eyebrow">DOCUMENT TAGS</span>
          <h4>
            Tags for #{documentId}
          </h4>
          <p>{documentTitle}</p>
        </div>
      </div>

      {error && (
        <div className="error-banner">{error}</div>
      )}

      {notice && (
        <div className="document-notice">{notice}</div>
      )}

      {loading ? (
        <p>Loading tags…</p>
      ) : (
        <div className="document-tag-list">
          {tags.length === 0 && (
            <p>No tags assigned.</p>
          )}

          {tags.map((tag) => (
            <span
              className="document-tag"
              key={tag.tag_id}
            >
              <span>{tag.name}</span>

              <button
                type="button"
                disabled={saving}
                onClick={() => handleRemove(tag)}
                aria-label={`Remove ${tag.name}`}
                title={`Remove ${tag.name}`}
              >
                ×
              </button>
            </span>
          ))}
        </div>
      )}

      <form
        className="document-tag-form"
        onSubmit={handleAdd}
      >
        <input
          type="text"
          value={name}
          maxLength={100}
          placeholder="Enter a tag name..."
          onChange={(event) => setName(event.target.value)}
          disabled={saving || loading}
          aria-label="New tag name"
        />

        <button
          type="submit"
          className="document-primary-button"
          disabled={saving || loading || !name.trim()}
        >
          {saving ? 'Saving…' : 'Add Tag'}
        </button>
      </form>
    </section>
  )
}
