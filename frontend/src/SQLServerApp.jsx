import { useState } from 'react'
import { sqlserverApi } from './sqlserverApi'
import DocumentsPage from './components/sqlserver/DocumentsPage'
import StatisticsPage from './components/sqlserver/StatisticsPage'
import './App.css'
import './light-theme.css'
import './components/sqlserver/DocumentsPage.css'

const METHODS = [
  { id: 'hybrid', label: 'Hybrid' },
  { id: 'vector', label: 'Vector' },
  { id: 'lexical', label: 'Lexical' },
]

function formatMs(value) {
  return value == null ? '—' : `${Number(value).toFixed(2)} ms`
}

function formatScore(value, digits = 4) {
  return value == null ? '—' : Number(value).toFixed(digits)
}

export default function SQLServerApp() {
  const [page, setPage] = useState('search')
  const [method, setMethod] = useState('hybrid')
  const [query, setQuery] = useState('hybrid retrieval')
  const [lexicalWeight, setLexicalWeight] = useState(0.5)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  async function handleSearch(event) {
    event.preventDefault()

    const cleanQuery = query.trim()
    if (!cleanQuery || loading) return

    setLoading(true)
    setError('')
    setResult(null)

    try {
      let data

      if (method === 'lexical') {
        data = await sqlserverApi.lexical(cleanQuery)
      } else if (method === 'vector') {
        data = await sqlserverApi.vector(cleanQuery)
      } else {
        data = await sqlserverApi.hybrid(
          cleanQuery,
          10,
          50,
          lexicalWeight,
        )
      }

      setResult(data)
    } catch (err) {
      setError(`Search failed: ${err.message}`)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">HV</div>
          <div>
            <h1>Hybrid Vector Retrieval</h1>
            <p>SQL Server 2025 · Native VECTOR · Full-Text Search</p>
          </div>
        </div>
      </header>

      <nav className="sqlserver-navigation">
        <button
          type="button"
          className={page === 'search' ? 'active' : ''}
          onClick={() => setPage('search')}
        >
          Search
        </button>

        <button
          type="button"
          className={page === 'documents' ? 'active' : ''}
          onClick={() => setPage('documents')}
        >
          Documents
        </button>

        <button
          type="button"
          className={page === 'statistics' ? 'active' : ''}
          onClick={() => setPage('statistics')}
        >
          Statistics
        </button>
      </nav>

      <main>
        {page === 'documents' ? (
          <DocumentsPage />
        ) : page === 'statistics' ? (
          <StatisticsPage />
        ) : (
          <>
        <section className="hero">
          <div>
            <span className="eyebrow">
              SQL SERVER RETRIEVAL DASHBOARD
            </span>
            <h2 className="editorial-hero-title">
              <span>Hybrid Search with Native</span>
              <em>SQL Server.</em>
            </h2>
            <p>
              Compare SQL Server Full-Text Search,
              exact cosine vector retrieval, and
              weighted Reciprocal Rank Fusion.
            </p>
          </div>

          <div className="hero-meta retrieval-pipeline pipeline-horizontal">
            <span className="pipeline-eyebrow">
              RETRIEVAL PIPELINE
            </span>

            <div className="pipeline-horizontal-flow">
              <div className="pipeline-query">
                Query
              </div>

              <div className="pipeline-connector">→</div>

              <div className="pipeline-branches">
                <div className="pipeline-node">
                  <strong>SQL Server FTS</strong>
                  <span>Lexical</span>
                </div>

                <div className="pipeline-node">
                  <strong>BGE Embedding</strong>
                  <span>Vector</span>
                </div>
              </div>

              <div className="pipeline-connector">→</div>

              <div className="pipeline-fusion">
                Weighted RRF
              </div>

              <div className="pipeline-connector">→</div>

              <div className="pipeline-results">
                Results
              </div>
            </div>

            <div className="pipeline-model">
              <span>EMBEDDING MODEL</span>
              <strong>BAAI/bge-small-en-v1.5</strong>
              <span>384 dimensions · Exact cosine</span>
            </div>
          </div>
        </section>

        <section className="panel search-panel">
          <div className="section-heading">
            <div>
              <span className="eyebrow">SEARCH</span>
              <h3>Query the documents</h3>
            </div>

            <div className="method-tabs">
              {METHODS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={method === item.id ? 'active' : ''}
                  onClick={() => {
                    setMethod(item.id)
                    setResult(null)
                    setError('')
                  }}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          {method === 'hybrid' && (
            <div className="fusion-selector">
              <label htmlFor="lexical-weight">
                Lexical weight: {Math.round(lexicalWeight * 100)}%
                {' · '}
                Vector weight: {Math.round((1 - lexicalWeight) * 100)}%
              </label>

              <input
                id="lexical-weight"
                type="range"
                min="0"
                max="100"
                step="10"
                value={Math.round(lexicalWeight * 100)}
                onChange={(event) => {
                  setLexicalWeight(Number(event.target.value) / 100)
                  setResult(null)
                }}
              />
            </div>
          )}

          <form className="search-form" onSubmit={handleSearch}>
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search SQL Server documents..."
              aria-label="Search query"
            />

            <button type="submit" disabled={loading}>
              {loading ? 'Searching…' : 'Search'}
            </button>
          </form>

          <div className="search-caption">
            {method === 'hybrid' &&
              'SQL Server FTS + Exact Vector → Weighted RRF'}
            {method === 'vector' &&
              'BGE-small-en-v1.5 embeddings + SQL Server exact cosine distance'}
            {method === 'lexical' &&
              'SQL Server native Full-Text Search'}
          </div>
        </section>



        {error && <div className="error-banner">{error}</div>}

        {result && (
          <>
            <section className="performance-grid">
              {[
                ['EMBEDDING', result.embedding_ms],
                ['LEXICAL', result.lexical_ms],
                ['VECTOR', result.vector_ms],
                ['RETRIEVAL', result.retrieval_ms],
                ['FUSION', result.fusion_ms],
                ['TOTAL', result.total_ms],
              ]
                .filter(([, value]) => value != null)
                .map(([label, value]) => (
                  <article className="stat-card" key={label}>
                    <span className="stat-label">{label}</span>
                    <strong>{formatMs(value)}</strong>
                    <span className="stat-detail">Measured latency</span>
                  </article>
                ))}
            </section>

            <section className="panel results-panel">
              <div className="section-heading">
                <div>
                  <span className="eyebrow">RESULTS</span>
                  <h3>{result.results.length} documents returned</h3>
                </div>
                <span className="query-label">“{result.query}”</span>
              </div>

              {result.results.length === 0 && (
                <p className="empty-state">
                  No matching documents. Verify that the database
                  contains indexed documents.
                </p>
              )}

              <div className="results-list">
                {result.results.map((item, index) => (
                  <article
                    className="result-card"
                    key={item.document_id}
                  >
                    <div className="result-rank">
                      #{String(index + 1).padStart(2, '0')}
                    </div>

                    <div className="result-body">
                      <div className="result-meta">
                        <span>Document {item.document_id}</span>

                        {item.score != null && (
                          <span>FTS {formatScore(item.score)}</span>
                        )}

                        {item.distance != null && (
                          <span>
                            Distance {formatScore(item.distance)}
                          </span>
                        )}

                        {item.similarity != null && (
                          <span>
                            Similarity {formatScore(item.similarity)}
                          </span>
                        )}

                        {item.rrf_score != null && (
                          <span>
                            RRF {formatScore(item.rrf_score, 6)}
                          </span>
                        )}

                        {item.lexical_rank != null && (
                          <span>Lexical #{item.lexical_rank}</span>
                        )}

                        {item.vector_rank != null && (
                          <span>Vector #{item.vector_rank}</span>
                        )}
                      </div>

                      <p>{item.content}</p>
                    </div>
                  </article>
                ))}
              </div>
            </section>
          </>
        )}
          </>
        )}
      </main>

      <footer>
        Hybrid Vector Retrieval · SQL Server 2025 ·
        Native FTS · VECTOR(384) · Weighted RRF
      </footer>
    </div>
  )
}
