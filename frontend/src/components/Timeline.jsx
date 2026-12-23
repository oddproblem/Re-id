import { clock } from '../format'

/** One lane per recording. Each mark is a sighting, placed by its time in that recording. */
export default function Timeline({ matches, cutoff, active, onPick }) {
  const lanes = new Map()
  for (const m of matches) {
    const key = `${m.metadata.camera_id}|${m.metadata.video_source}`
    if (!lanes.has(key)) lanes.set(key, { ...m.metadata, marks: [] })
    lanes.get(key).marks.push(m)
  }
  const end = Math.max(60, ...matches.map((m) => m.metadata.timestamp_sec || 0)) * 1.04
  const step = [15, 30, 60, 120, 300, 600, 1800, 3600].find((s) => end / s <= 7) || 7200
  const ticks = Array.from({ length: Math.floor(end / step) + 1 }, (_, i) => i * step)
  const at = (sec) => `${((sec || 0) / end) * 100}%`

  return (
    <div className="lanes" role="group" aria-label="Sightings by camera and time">
      {[...lanes.values()].map((lane) => (
        <div className="lane" key={`${lane.camera_id}|${lane.video_source}`}>
          <p>
            <b>{lane.camera_id}</b>
            <span>{lane.location}</span>
          </p>
          <div className="track">
            {ticks.map((t) => <i key={t} style={{ left: at(t) }} />)}
            {lane.marks.map((m) => (
              <button
                key={m.key}
                className={m.score >= cutoff ? 'mark' : 'mark weak'}
                aria-pressed={active === m.key}
                style={{ left: at(m.metadata.timestamp_sec), '--h': `${Math.round(30 + 70 * Math.min(1, Math.max(0, m.score) / 0.7))}%` }}
                onClick={() => onPick(m.key)}
                aria-label={`${lane.camera_id} at ${clock(m.metadata.timestamp_sec)}, similarity ${m.score.toFixed(2)}`}
                title={`${clock(m.metadata.timestamp_sec)}, similarity ${m.score.toFixed(2)}`}
              />
            ))}
          </div>
        </div>
      ))}
      <div className="lane axis" aria-hidden="true">
        <p><span>Time in recording</span></p>
        <div className="track">{ticks.map((t) => <small key={t} style={{ left: at(t) }}>{clock(t)}</small>)}</div>
      </div>
    </div>
  )
}
