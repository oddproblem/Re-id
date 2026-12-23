import { useEffect, useRef, useState } from 'react'
import { searchFace } from '../api'
import ResultCard from '../components/ResultCard'
import Timeline from '../components/Timeline'

const DEFAULT_CUTOFF = 0.25 // eval/results/feedback_eval.md: best F1 at 0.245

export default function SearchPage({ stats, onAddFootage }) {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [matches, setMatches] = useState(null)
  const [state, setState] = useState('idle') // idle | searching | done | error
  const [error, setError] = useState(null)
  const [cutoff, setCutoff] = useState(DEFAULT_CUTOFF)
  const [showWeak, setShowWeak] = useState(false)
  const [active, setActive] = useState(null)
  const [over, setOver] = useState(false)
  const cards = useRef({})
  const run = useRef(0)

  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview])

  const search = async (photo) => {
    const mine = ++run.current
    setState('searching')
    setError(null)
    setMatches(null)
    setActive(null)
    try {
      const data = await searchFace(photo)
      if (mine !== run.current) return // a newer photo was chosen meanwhile
      setMatches(data.matches.map((m, i) => ({ ...m, key: `${m.id}-${i}` })))
      setState('done')
    } catch (e) {
      if (mine !== run.current) return
      setError(e.message)
      setState('error')
    }
  }

  const choose = (photo) => {
    if (!photo) return
    if (!photo.type.startsWith('image/')) {
      setError('That file is not an image. Choose a JPG or PNG photo.')
      setState('error')
      return
    }
    setFile(photo)
    setPreview(URL.createObjectURL(photo))
    setShowWeak(false)
    search(photo)
  }

  const strong = matches?.filter((m) => m.score >= cutoff) ?? []
  const weak = matches?.filter((m) => m.score < cutoff) ?? []
  const shown = showWeak ? [...strong, ...weak] : strong
  const cameras = new Set(strong.map((m) => m.metadata.camera_id)).size

  const pick = (key) => {
    setActive(key)
    const m = matches.find((x) => x.key === key)
    if (m.score < cutoff) setShowWeak(true)
    requestAnimationFrame(() => requestAnimationFrame(() => {
      const calm = matchMedia('(prefers-reduced-motion: reduce)').matches
      cards.current[key]?.scrollIntoView({ block: 'center', behavior: calm ? 'auto' : 'smooth' })
      cards.current[key]?.focus({ preventScroll: true })
    }))
  }

  return (
    <div className="search">
      <aside className="query">
        <label
          className="drop portrait"
          data-over={over || undefined}
          onDragOver={(e) => { e.preventDefault(); setOver(true) }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); choose(e.dataTransfer.files[0]) }}
        >
          <input type="file" accept="image/*" onChange={(e) => { choose(e.target.files[0]); e.target.value = '' }} />
          {preview ? <img src={preview} alt="The person you are looking for" /> : <span><b>Choose a photo</b>or drop one here</span>}
        </label>
        {file ? (
          <p className="file" title={file.name}>{file.name}</p>
        ) : (
          <p className="hint">One clear face, looking roughly at the camera, at least 30 pixels wide.</p>
        )}
        {matches?.length > 0 && (
          <div className="cutoff">
            <label htmlFor="cutoff">How alike must faces be? <output>{cutoff.toFixed(2)}</output></label>
            <input id="cutoff" type="range" min="0" max="0.7" step="0.01" value={cutoff} onChange={(e) => setCutoff(Number(e.target.value))} />
            <p className="hint">
              Higher shows fewer, surer results. In a test on 139 labelled results, a cut-off near 0.25 was right 98% of the time and found 69% of the true matches.
              {cutoff !== DEFAULT_CUTOFF && <> <button className="link" onClick={() => setCutoff(DEFAULT_CUTOFF)}>Back to 0.25</button></>}
            </p>
          </div>
        )}
      </aside>

      <section aria-live="polite" aria-busy={state === 'searching'}>
        {state === 'idle' && (
          <div className="blank">
            <h2>Where was this person seen?</h2>
            <p>Add a photo of a face. You will get every camera and time where a similar face was recorded.</p>
            {stats && stats.persons_indexed === 0 && (
              <p>There is no footage yet. <button className="link" onClick={onAddFootage}>Add footage first</button></p>
            )}
          </div>
        )}
        {state === 'searching' && <div className="blank"><h2>Comparing faces…</h2><div className="working" /></div>}
        {state === 'error' && (
          <div className="blank" role="alert">
            <h2>The search did not run</h2>
            <p className="error">{error}</p>
            {file && <button className="button" onClick={() => search(file)}>Search again</button>}
          </div>
        )}
        {state === 'done' && (
          <>
            <h2>
              {strong.length === 0
                ? 'No close match on any camera'
                : `Seen ${strong.length} time${strong.length === 1 ? '' : 's'} on ${cameras} camera${cameras === 1 ? '' : 's'}`}
            </h2>
            {strong.length === 0 && (
              <p className="lead">
                {matches.length === 0 ? <>The index is empty. <button className="link" onClick={onAddFootage}>Add footage</button></> : 'Lower the cut-off to see weaker results, or try a clearer photo.'}
              </p>
            )}
            {matches.length > 0 && <Timeline matches={matches} cutoff={cutoff} active={active} onPick={pick} />}
            {shown.length > 0 && (
              <div className="crops">
                {shown.map((m) => (
                  <ResultCard key={m.key} match={m} queryFilename={file.name} active={active === m.key} cardRef={(el) => { cards.current[m.key] = el }} />
                ))}
              </div>
            )}
            {weak.length > 0 && (
              <button className="button quiet" onClick={() => setShowWeak(!showWeak)}>
                {showWeak ? 'Hide' : 'Show'} {weak.length} weaker result{weak.length === 1 ? '' : 's'}
              </button>
            )}
          </>
        )}
      </section>
    </div>
  )
}
