export const clock = (sec) => {
  const s = Math.max(0, Math.floor(sec || 0))
  const h = Math.floor(s / 3600)
  const mm = String(Math.floor((s % 3600) / 60)).padStart(2, '0')
  const ss = String(s % 60).padStart(2, '0')
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`
}

export const megabytes = (bytes) => `${(bytes / 1048576).toFixed(1)} MB`

/** MainEntrance_CAM01.mp4 -> camera CAM01, location Main Entrance */
export function readFilename(filename) {
  const base = filename.replace(/\.[^.]+$/, '')
  const tokens = base.split(/[_-]+/).filter(Boolean)
  const title = (list) =>
    list.join(' ').replace(/([a-z])([A-Z])/g, '$1 $2').trim().replace(/\b\w/g, (c) => c.toUpperCase())
  const cam = tokens.findIndex((t) => /cam/i.test(t) || /^[A-Z]{2,}\d+$/.test(t))
  if (cam !== -1) return { camera_id: tokens[cam].trim(), location: title(tokens.filter((_, i) => i !== cam)) }
  if (tokens.length > 1) return { camera_id: tokens.at(-1).trim(), location: title(tokens.slice(0, -1)) }
  return { camera_id: '', location: title(tokens) }
}
