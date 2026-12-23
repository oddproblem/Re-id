import { useEffect, useRef, useState } from 'react'
import { rebuildStatus, startRebuild } from '../api'
import { clock } from '../format'

export default function IndexPage({ stats, offline, refresh }) {
  const [job, setJob] = useState({ state: 'idle' })
  const timer = useRef(null)

  useEffect(() => () => clearInterval(timer.current), [])

  const rebuild = async () => {
    setJob({ state: 'reindexing' })
    try {
      await startRebuild()
    } catch (e) {
      setJob({ state: 'error', error: e.message })
      return
    }
    clearInterval(timer.current)
    timer.current = setInterval(async () => {
      try {
        const s = await rebuildStatus()
        setJob(s)
        if (s.state === 'done' || s.state === 'error') {
          clearInterval(timer.current)
          refresh()
        }
      } catch (e) {
        clearInterval(timer.current)
        setJob({ state: 'error', error: e.message })
      }
    }, 1500)
  }

  if (!stats) return <div className="blank"><h2>{offline ? 'The server is not answering' : 'Loading…'}</h2>{offline && <p>Start the backend on port 8000. This page will fill in by itself.</p>}</div>

  const { total, correct, incorrect } = stats.feedback
  const running = job.state === 'reindexing'

  return (
    <div className="index">
      <section>
        <h2>What is stored</h2>
        <dl>
          <div><dt>Faces you can search</dt><dd>{stats.persons_indexed.toLocaleString()}</dd></div>
          <div><dt>Face images on disk</dt><dd>{stats.crops_saved.toLocaleString()}<small>{stats.disk_mb.crops} MB</small></dd></div>
          <div><dt>Recordings</dt><dd>{stats.videos_uploaded.toLocaleString()}<small>{stats.disk_mb.uploads} MB</small></dd></div>
        </dl>
      </section>

      <section>
        <h2>Your answers so far</h2>
        {total === 0 ? (
          <p className="lead">None yet. When you search, mark results as “Same person” or “Not them”.</p>
        ) : (
          <>
            <div className="split" role="img" aria-label={`${correct} same person, ${incorrect} not them`}>
              <i style={{ flexGrow: correct }} /><i style={{ flexGrow: incorrect }} />
            </div>
            <p className="split-key"><span><b>{correct}</b> same person</span><span><b>{incorrect}</b> not them</span></p>
          </>
        )}
        <p className="hint">These answers measure the search and can train a better face model. Training is a separate step run from the command line: see <code>finetune/README.md</code>. Nothing on this page changes the model.</p>
      </section>

      <section>
        <h2>Rebuild the index</h2>
        <p className="lead">Reads every stored face image again and builds a new search index. Do this after changing the face model or removing images.</p>
        <button className="button" onClick={rebuild} disabled={running || stats.crops_saved === 0}>{running ? 'Rebuilding…' : 'Rebuild index'}</button>
        {stats.crops_saved === 0 && <p className="hint">There are no face images yet. Add footage first.</p>}
        <div aria-live="polite">
          {running && <><div className="working" /><p className="hint">Reading {stats.crops_saved.toLocaleString()} images{job.duration_sec != null && `, ${clock(job.duration_sec)} so far`}</p></>}
          {job.state === 'done' && <p className="ok">Index rebuilt with {job.result.crops_reindexed.toLocaleString()} faces in {clock(job.duration_sec)}.{job.result.crops_skipped > 0 && ` ${job.result.crops_skipped} image${job.result.crops_skipped === 1 ? ' was' : 's were'} skipped because no face was found.`}</p>}
          {job.state === 'error' && <p className="error" role="alert">The rebuild stopped. {job.error}</p>}
        </div>
      </section>
    </div>
  )
}
