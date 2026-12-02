import { useEffect, useState } from 'react'
import { sqlserverApi } from '../../sqlserverApi'
import './StatisticsPage.css'

function formatNumber(value) {
  return Number(value ?? 0).toLocaleString()
}

function formatLatency(value) {
  return value == null
    ? '—'
    : `${Number(value).toFixed(2)} ms`
}

function formatDate(value) {
  if (!value) return '—'

  // SQL Server stores UTC timestamps without timezone offsets.
  const date = new Date(`${value}Z`)

  if (Number.isNaN(date.getTime())) return value

  return date.toLocaleString('zh-TW', {
    timeZone: 'Asia/Taipei',
    hour12: false,
  })
}

export default function StatisticsPage() {
  const [overview, setOverview] = useState(null)
  const [history, setHistory] = useState([])
  const [audit, setAudit] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  async function loadStatistics() {
    setLoading(true)
    setError('')

    try {
      const [overviewData, historyData, auditData] =
        await Promise.all([
          sqlserverApi.getStatisticsOverview(),
          sqlserverApi.getStatisticsHistory(20),
          sqlserverApi.getStatisticsAudit(20),
        ])

      setOverview(overviewData)
      setHistory(historyData)
      setAudit(auditData)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    let active = true

    async function initializeStatistics() {
      try {
        const [overviewData, historyData, auditData] =
          await Promise.all([
            sqlserverApi.getStatisticsOverview(),
            sqlserverApi.getStatisticsHistory(20),
            sqlserverApi.getStatisticsAudit(20),
          ])

        if (!active) return

        setOverview(overviewData)
        setHistory(historyData)
        setAudit(auditData)
      } catch (err) {
        if (active) setError(err.message)
      } finally {
        if (active) setLoading(false)
      }
    }

    initializeStatistics()

    return () => {
      active = false
    }
  }, [])

  return (
    <div className="statistics-page">
      <header className="statistics-header">
        <div>
          <span className="eyebrow">
            SQL SERVER DATABASE ANALYTICS
          </span>

          <h2>Database Statistics</h2>

          <p>
            Document inventory, retrieval activity,
            search history, and database audit records.
          </p>
        </div>

        <button
          type="button"
          className="statistics-refresh"
          onClick={loadStatistics}
          disabled={loading}
        >
          {loading ? 'Loading…' : 'Refresh'}
        </button>
      </header>

      {error && (
        <div className="statistics-error" role="alert">
          Failed to load statistics: {error}
        </div>
      )}

      {loading && !overview && (
        <p className="statistics-loading">
          Loading database statistics…
        </p>
      )}

      {overview && (
        <>
          <section className="statistics-cards">
            <article className="statistics-card">
              <span>Documents</span>
              <strong>
                {formatNumber(overview.document_count)}
              </strong>
              <small>Stored documents</small>
            </article>

            <article className="statistics-card">
              <span>Chunks</span>
              <strong>
                {formatNumber(overview.chunk_count)}
              </strong>
              <small>Indexed text chunks</small>
            </article>

            <article className="statistics-card">
              <span>Total Searches</span>
              <strong>
                {formatNumber(overview.total_searches)}
              </strong>
              <small>Recorded search requests</small>
            </article>
          </section>

          <section className="statistics-panel">
            <div className="statistics-section-heading">
              <div>
                <span className="eyebrow">
                  RETRIEVAL ACTIVITY
                </span>

                <h3>Search Statistics</h3>
              </div>
            </div>

            <div className="statistics-table-wrap">
              <table className="statistics-table">
                <thead>
                  <tr>
                    <th>Search Mode</th>
                    <th>Requests</th>
                    <th>Average Latency</th>
                    <th>Total Results</th>
                  </tr>
                </thead>

                <tbody>
                  {overview.search_statistics.map((item) => (
                    <tr key={item.search_type}>
                      <td>
                        <span className="statistics-badge">
                          {item.search_type}
                        </span>
                      </td>

                      <td>
                        {formatNumber(item.total_searches)}
                      </td>

                      <td>
                        {formatLatency(item.avg_latency_ms)}
                      </td>

                      <td>
                        {formatNumber(item.total_results)}
                      </td>
                    </tr>
                  ))}

                  {overview.search_statistics.length === 0 && (
                    <tr>
                      <td colSpan={4}>
                        No search history recorded.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>

            <p className="statistics-note">
              Historical development requests only.
              These averages are not controlled benchmark
              measurements and should not be used for
              direct performance comparisons.
            </p>
          </section>

          <section className="statistics-panel">
            <div className="statistics-section-heading">
              <div>
                <span className="eyebrow">
                  SEARCH HISTORY
                </span>

                <h3>Recent Queries</h3>
              </div>
            </div>

            <div className="statistics-table-wrap">
              <table className="statistics-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Query</th>
                    <th>Mode</th>
                    <th>Results</th>
                    <th>Latency</th>
                    <th>Time</th>
                  </tr>
                </thead>

                <tbody>
                  {history.map((item) => (
                    <tr key={item.search_id}>
                      <td>#{item.search_id}</td>

                      <td className="statistics-query">
                        {item.query}
                      </td>

                      <td>
                        <span className="statistics-badge">
                          {item.search_type}
                        </span>
                      </td>

                      <td>
                        {formatNumber(item.result_count)}
                      </td>

                      <td>
                        {formatLatency(item.latency_ms)}
                      </td>

                      <td>
                        {formatDate(item.created_at)}
                      </td>
                    </tr>
                  ))}

                  {history.length === 0 && (
                    <tr>
                      <td colSpan={6}>
                        No recent queries.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="statistics-panel">
            <div className="statistics-section-heading">
              <div>
                <span className="eyebrow">
                  DATABASE TRIGGERS
                </span>

                <h3>Document Audit Log</h3>
              </div>
            </div>

            <div className="statistics-table-wrap">
              <table className="statistics-table">
                <thead>
                  <tr>
                    <th>Audit ID</th>
                    <th>Document</th>
                    <th>Operation</th>
                    <th>Previous Title</th>
                    <th>New Title</th>
                    <th>Time</th>
                  </tr>
                </thead>

                <tbody>
                  {audit.map((item) => (
                    <tr key={item.audit_id}>
                      <td>#{item.audit_id}</td>

                      <td>#{item.document_id}</td>

                      <td>
                        <span
                          className={
                            `statistics-badge operation-${item.operation.toLowerCase()}`
                          }
                        >
                          {item.operation}
                        </span>
                      </td>

                      <td>{item.old_title ?? '—'}</td>

                      <td>{item.new_title ?? '—'}</td>

                      <td>
                        {formatDate(item.changed_at)}
                      </td>
                    </tr>
                  ))}

                  {audit.length === 0 && (
                    <tr>
                      <td colSpan={6}>
                        No audit records.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  )
}
