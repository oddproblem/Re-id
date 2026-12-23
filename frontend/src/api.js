// Every call returns the parsed body, or throws an Error with a message worth showing.
async function call(path, options) {
  let res
  try {
    res = await fetch(path, options)
  } catch {
    throw new Error('The server is not answering. Start the backend on port 8000 and try again.')
  }
  const body = await res.json().catch(() => null)
  if (!res.ok) throw new Error(typeof body?.detail === 'string' ? body.detail : `The server returned an error (${res.status}).`)
  return body
}

const form = (fields) => {
  const f = new FormData()
  Object.entries(fields).forEach(([k, v]) => f.append(k, v))
  return { method: 'POST', body: f }
}

export const getStats = () => call('/api/stats/')
export const searchFace = (file) => call('/api/search/', form({ file }))
export const sendFeedback = (body) =>
  call('/api/feedback/', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
export const addVideo = ({ file, camera_id, location }) => call('/api/ingest/', form({ file, camera_id, location }))
export const videoStatus = (id) => call(`/api/ingest/status/${id}`)
export const startRebuild = () => call('/api/retrain/start', { method: 'POST' })
export const rebuildStatus = () => call('/api/retrain/status')
