import { useState } from 'react'
import { sendFeedback } from '../api'
import { clock } from '../format'

export default function ResultCard({ match, queryFilename, active, cardRef }) {
  const { score, id, metadata: m } = match
  const [answer, setAnswer] = useState(null)
  const [error, setError] = useState(null)
  const [noImage, setNoImage] = useState(false)

  const reply = async (isCorrect) => {
    const before = answer
    setAnswer(isCorrect)
    setError(null)
    try {
      await sendFeedback({
        result_id: id,
        query_filename: queryFilename,
        crop_filename: m.crop_url?.split('/').pop() || '',
        is_correct: isCorrect,
      })
    } catch (e) {
      setAnswer(before) // do not show an answer the server never got
      setError(e.message)
    }
  }

  return (
    <article className="crop" ref={cardRef} data-active={active || undefined} tabIndex={-1}>
      <div className="crop-image">
        {noImage ? <span>Image missing</span> : <img src={m.crop_url} alt={`Face seen on ${m.camera_id} at ${clock(m.timestamp_sec)}`} loading="lazy" onError={() => setNoImage(true)} />}
        <time>{clock(m.timestamp_sec)}</time>
      </div>
      <div className="crop-text">
        <h3>{m.camera_id} <span title="Cosine similarity between the two faces, up to 1">{score.toFixed(2)}</span></h3>
        <p>{m.location}</p>
        <p className="file" title={m.video_source}>{m.video_source}</p>
      </div>
      <div className="answer" role="group" aria-label="Is this the same person?">
        <button aria-pressed={answer === true} className="yes" onClick={() => reply(true)}>Same person</button>
        <button aria-pressed={answer === false} className="no" onClick={() => reply(false)}>Not them</button>
      </div>
      {error && <p className="error small" role="alert">Not saved. {error}</p>}
    </article>
  )
}
