const API_BASE = (
  import.meta.env.VITE_SQLSERVER_API_BASE ??
  'http://127.0.0.1:8001'
).replace(/\/+$/, '')

async function request(path, options = {}) {
  const { method = 'GET', payload } = options

  const response = await fetch(`${API_BASE}${path}`, {
    method,
    headers: payload === undefined
      ? undefined
      : { 'Content-Type': 'application/json' },
    body: payload === undefined
      ? undefined
      : JSON.stringify(payload),
  })

  if (!response.ok) {
    let detail = `HTTP ${response.status}`

    try {
      const body = await response.json()
      detail =
        typeof body.detail === 'string'
          ? body.detail
          : JSON.stringify(body.detail ?? body)
    } catch {
      // Preserve HTTP status.
    }

    throw new Error(detail)
  }

  if (response.status === 204) {
    return null
  }

  return response.json()
}

function post(path, payload) {
  return request(path, { method: 'POST', payload })
}

export const sqlserverApi = {
  lexical(query, topK = 10) {
    return post('/search/lexical', {
      query,
      top_k: topK,
    })
  },

  vector(query, topK = 10) {
    return post('/search/vector', {
      query,
      top_k: topK,
    })
  },

  hybrid(
    query,
    topK = 10,
    candidateK = 50,
    lexicalWeight = 0.5,
  ) {
    return post('/search/hybrid', {
      query,
      corpus: 'application',
      lexical_backend: 'postgresql_fts',
      top_k: topK,
      candidate_k: candidateK,
      rrf_k: 60,
      lexical_weight: lexicalWeight,
      dense_weight: 1 - lexicalWeight,
    })
  },

  listDocuments(limit = 20, offset = 0) {
    const params = new URLSearchParams({
      limit: String(limit),
      offset: String(offset),
    })

    return request(`/documents?${params}`)
  },

  getDocument(documentId) {
    return request(`/documents/${encodeURIComponent(documentId)}`)
  },

  createDocument(payload) {
    return post('/documents', payload)
  },

  updateDocument(documentId, payload) {
    return request(
      `/documents/${encodeURIComponent(documentId)}`,
      { method: 'PUT', payload },
    )
  },


  listDocumentTags(documentId) {
    return request(
      `/documents/${encodeURIComponent(documentId)}/tags`
    )
  },

  addDocumentTag(documentId, name) {
    return post(
      `/documents/${encodeURIComponent(documentId)}/tags`,
      { name }
    )
  },

  removeDocumentTag(documentId, tagId) {
    return request(
      `/documents/${encodeURIComponent(documentId)}/tags/${encodeURIComponent(tagId)}`,
      { method: 'DELETE' }
    )
  },

  deleteDocument(documentId) {
    return request(
      `/documents/${encodeURIComponent(documentId)}`,
      { method: 'DELETE' },
    )
  },

  getStatisticsOverview() {
    return request('/statistics/overview')
  },

  getStatisticsHistory(limit = 10) {
    return request(
      `/statistics/history?limit=${encodeURIComponent(limit)}`
    )
  },

  getStatisticsAudit(limit = 10) {
    return request(
      `/statistics/audit?limit=${encodeURIComponent(limit)}`
    )
  },
}
