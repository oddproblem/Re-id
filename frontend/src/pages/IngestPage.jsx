import { useEffect, useRef, useState } from 'react'
import { addVideo, videoStatus } from '../api'
import { clock, megabytes, readFilename } from '../format'

const WORDS = { waiting: 'Not started', uploading: 'Uploading', processing: 'Finding faces', done: 'Added', error: 'Failed' }
let nextId = 1

export default function IngestPage({ onIndexed }) {
  const [queue, setQueue] = useState([])
  const [sending, setSending] = useState(false)
  const [over, setOver] = useState(false)
  const timers = useRef({})

  useEffect(() => {
    const t = timers.current
    return () => Object.values(t).forEach(clearInterval)
  }, [])

  const patch = (id, change) => setQueue((q) => q.map((v) => (v.id === id ? { ...v, ...change } : v)))

  const add = (files) => {
    const videos = [...files].filter((f) => f.type.startsWith('video/') || /\.(mp4|avi|mkv|mov|wmv|flv|m4v)$/i.test(f.name))
    setQueue((q) => [...q, ...videos.map((file) => ({ id: nextId++, file, ...readFilename(file.name), state: 'waiting' }))])
  }

  const watch = (id, job) => {
    const check = async () => {
      try {
        const s = await videoStatus(job)
        if (s.state === 'done' || s.state === 'error') {
          clearInterval(timers.current[id])
          delete timers.current[id]
          patch(id, s.state === 'done' ? { state: 'done', result: s.result } : { state: 'error', error: s.error })
          onIndexed()
        } else patch(id, { seconds: s.duration_sec })
      } catch (e) {
        patch(id, { note: e.message }) // keep checking, the server may come back
      }
    }
    check()
    timers.current[id] = setInterval(check, 2000)
  }

  const start = async () => {
    setSending(true)
    for (const v of queue.filter((x) => x.state === 'waiting' && x.camera_id && x.location)) {
      patch(v.id, { state: 'uploading' })
      try {
        const r = await addVideo(v)
        patch(v.id, { state: 'processing' })
        watch(v.id, r.job_id)
      } catch (e) {
        patch(v.id, { state: 'error', error: e.message })
      }
    }
    setSending(false)
  }

  const waiting = queue.filter((v) => v.state === 'waiting')
  const ready = waiting.filter((v) => v.camera_id && v.location)
  const finished = queue.some((v) => v.state === 'done' || v.state === 'error')

  return (
    <div className="ingest">
      <h2>Add camera recordings</h2>
      <p className="lead">Faces are found and stored in the background, so you can keep searching. Name files like <code>MainEntrance_CAM01.mp4</code> and the camera and place are filled in for you.</p>
      <label
        className="drop wide"
        data-over={over || undefined}
        onDragOver={(e) => { e.preventDefault(); setOver(true) }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); add(e.dataTransfer.files) }}
      >
        <input type="file" accept="video/*" multiple onChange={(e) => { add(e.target.files); e.target.value = '' }} />
        <span><b>Choose recordings</b>or drop them here. MP4, AVI, MKV or MOV</span>
      </label>

      {queue.length > 0 && (
        <>
          <ul className="queue">
            {queue.map((v) => (
              <li key={v.id} data-state={v.state}>
                <div className="q-file">
                  <b title={v.file.name}>{v.file.name}</b>
                  <span>{megabytes(v.file.size)}</span>
                </div>
                <label>Camera<input value={v.camera_id} disabled={v.state !== 'waiting'} placeholder="CAM01" onChange={(e) => patch(v.id, { camera_id: e.target.value })} /></label>
                <label>Place<input value={v.location} disabled={v.state !== 'waiting'} placeholder="Main entrance" onChange={(e) => patch(v.id, { location: e.target.value })} /></label>
                <div className="q-state">
                  <b>{WORDS[v.state]}{v.state === 'processing' && v.seconds != null && `, ${clock(v.seconds)}`}</b>
                  {v.state === 'waiting' && <button className="link" onClick={() => setQueue((q) => q.filter((x) => x.id !== v.id))}>Remove</button>}
                  {v.state === 'done' && <span>{v.result.persons_indexed} face{v.result.persons_indexed === 1 ? '' : 's'} from {v.result.frames_processed?.toLocaleString()} frames</span>}
                  {v.state === 'error' && <span className="error">{v.error || 'No reason given'} <button className="link" onClick={() => patch(v.id, { state: 'waiting', error: null })}>Try again</button></span>}
                  {v.state === 'processing' && v.note && <span className="error">{v.note}</span>}
                </div>
                {(v.state === 'uploading' || v.state === 'processing') && <div className="working" />}
              </li>
            ))}
          </ul>
          <div className="row">
            <button className="button" disabled={sending || ready.length === 0} onClick={start}>
              {sending ? 'Uploading…' : `Add ${ready.length} recording${ready.length === 1 ? '' : 's'}`}
            </button>
            {finished && <button className="button quiet" onClick={() => setQueue((q) => q.filter((v) => v.state !== 'done' && v.state !== 'error'))}>Clear finished</button>}
            {waiting.length > ready.length && <p className="hint">Fill in the camera and place to continue.</p>}
          </div>
        </>
      )}
    </div>
  )
}
