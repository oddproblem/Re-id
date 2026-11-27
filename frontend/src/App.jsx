import React, { useState, useEffect } from 'react'
import SearchPage from './pages/SearchPage'
import IngestPage from './pages/IngestPage'
import RetrainPage from './pages/RetrainPage'

const tabs = [
  { id: 'search',  label: '🔍 Search Person' },
  { id: 'ingest',  label: '📹 Ingest CCTV' },
  { id: 'retrain', label: '🧬 Fine-Tune' },
]

/* ── Live stats badge in header ─────────────────────── */
function StatsBadge() {
  const [stats, setStats] = useState(null)

  const fetchStats = async () => {
    try {
      const res = await fetch('/api/stats/')
      if (res.ok) setStats(await res.json())
    } catch (_) {}
  }

  useEffect(() => {
    fetchStats()
    const id = setInterval(fetchStats, 10000)  // refresh every 10s
    return () => clearInterval(id)
  }, [])

  if (!stats) return null

  return (
    <div className="hidden sm:flex items-center gap-3 text-xs text-gray-400">
      <span className="flex items-center gap-1.5 bg-white/5 border border-white/10 rounded-full px-3 py-1.5">
        <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
        <span className="text-white font-mono font-semibold">{stats.persons_indexed}</span>
        <span>persons indexed</span>
      </span>
      <span className="flex items-center gap-1.5 bg-white/5 border border-white/10 rounded-full px-3 py-1.5">
        <span>📹</span>
        <span className="text-white font-mono font-semibold">{stats.videos_uploaded}</span>
        <span>videos</span>
      </span>
      {stats.feedback?.total > 0 && (
        <span className="flex items-center gap-1.5 bg-white/5 border border-white/10 rounded-full px-3 py-1.5">
          <span>💬</span>
          <span className="text-white font-mono font-semibold">{stats.feedback.total}</span>
          <span>feedback</span>
        </span>
      )}
    </div>
  )
}

function App() {
  const [activeTab, setActiveTab] = useState('search')

  return (
    <div className="min-h-screen">
      {/* ── Header ─────────────────────────────── */}
      <header className="border-b border-white/10 backdrop-blur-md bg-white/5 sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center gap-6 flex-wrap">
          <h1 className="text-2xl font-extrabold tracking-tight bg-clip-text text-transparent bg-gradient-to-r from-cyan-400 via-blue-500 to-purple-500 shrink-0">
            ReID Surveillance
          </h1>

          <nav className="flex gap-1">
            {tabs.map(t => (
              <button
                key={t.id}
                onClick={() => setActiveTab(t.id)}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition-all cursor-pointer ${
                  activeTab === t.id
                    ? 'bg-white/15 text-white shadow-lg shadow-blue-500/10'
                    : 'text-gray-400 hover:text-white hover:bg-white/5'
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>

          <div className="ml-auto">
            <StatsBadge />
          </div>
        </div>
      </header>

      {/* ── Main Content ──────────────────────
           All pages stay mounted (never unmount) so
           in-flight jobs, state, and fetch calls survive
           tab switches.  Only the active tab is visible.
      ──────────────────────────────────────── */}
      <main className="max-w-7xl mx-auto px-6 py-8">
        <div style={{ display: activeTab === 'search'  ? undefined : 'none' }}>
          <SearchPage />
        </div>
        <div style={{ display: activeTab === 'ingest'  ? undefined : 'none' }}>
          <IngestPage />
        </div>
        <div style={{ display: activeTab === 'retrain' ? undefined : 'none' }}>
          <RetrainPage isActive={activeTab === 'retrain'} />
        </div>
      </main>
    </div>
  )
}

export default App
