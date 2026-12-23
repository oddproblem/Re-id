import { useCallback, useEffect, useState } from 'react'
import { getStats } from './api'
import SearchPage from './pages/SearchPage'
import IngestPage from './pages/IngestPage'
import IndexPage from './pages/IndexPage'

const PAGES = [
  { id: 'search', label: 'Find a person' },
  { id: 'ingest', label: 'Add footage' },
  { id: 'index', label: 'Index' },
]

export default function App() {
  const [page, setPage] = useState('search')
  const [stats, setStats] = useState(null)
  const [offline, setOffline] = useState(false)

  const refresh = useCallback(async () => {
    try {
      setStats(await getStats())
      setOffline(false)
    } catch {
      setOffline(true)
    }
  }, [])

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- first load, then every 10 s
    refresh()
    const id = setInterval(refresh, 10000)
    return () => clearInterval(id)
  }, [refresh])

  return (
    <>
      <header className="top">
        <div className="wrap top-row">
          <h1>Sightings</h1>
          <nav aria-label="Pages">
            {PAGES.map((p) => (
              <button key={p.id} onClick={() => setPage(p.id)} aria-current={page === p.id ? 'page' : undefined}>
                {p.label}
              </button>
            ))}
          </nav>
          <p className="top-stats">
            {offline
              ? 'Server not answering'
              : stats && `${stats.persons_indexed.toLocaleString()} faces from ${stats.videos_uploaded} recording${stats.videos_uploaded === 1 ? '' : 's'}`}
          </p>
        </div>
      </header>
      {/* Pages stay mounted so uploads and searches carry on when you switch. */}
      <main className="wrap">
        <div hidden={page !== 'search'}><SearchPage stats={stats} onAddFootage={() => setPage('ingest')} /></div>
        <div hidden={page !== 'ingest'}><IngestPage onIndexed={refresh} /></div>
        <div hidden={page !== 'index'}><IndexPage stats={stats} offline={offline} refresh={refresh} /></div>
      </main>
    </>
  )
}
