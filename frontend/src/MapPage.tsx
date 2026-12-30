import { useEffect, useMemo, useState } from 'react'
import { Failed } from './App'
import { useDays, useJson } from './data'
import { formatDay, HOUR, shipName, trackAfter, trackDays, trackUntil } from './logic'
import { ShipMap } from './ShipMap'
import { ShipPanel } from './ShipPanel'
import type { Point, ReplayIndex } from './types'

const START = { day: 5, hour: 12 } // a busy moment: 18 July, 12:00
const STEP_MS = 700
const NONE: Point[] = []

export function MapPage() {
  const { data, failed, retry } = useJson<ReplayIndex>('index.json')
  return (
    <main className="map-page">
      <div className="intro">
        <h1>Which ships will reach Los Angeles/Long Beach?</h1>
        <p className="badge">Historical replay, July 2025</p>
      </div>
      {failed ? <Failed what="the ship list" retry={retry} /> : data ? <Replay index={data} /> : <p className="notice" role="status">Loading ships…</p>}
    </main>
  )
}

function Replay({ index }: { index: ReplayIndex }) {
  const { days, trips } = index
  const [at, setAt] = useState(() => ({ day: Math.min(START.day, days.length - 1), hour: START.hour }))
  const [playing, setPlaying] = useState(false)
  const [selected, setSelected] = useState<number | null>(null)
  const [revealed, setRevealed] = useState(false)

  const today = days[at.day]!
  const time = Date.parse(`${today}T00:00:00Z`) + at.hour * HOUR
  const trip = selected === null ? null : trips[selected]!
  const forTrack = trip ? trackDays(days, trip, today, revealed) : []
  const { loaded, failed, retry } = useDays([today, ...forTrack]) // today first, then the track's other days
  const ready = !!loaded[today]
  const atEnd = at.day === days.length - 1 && at.hour === 23

  const ships = useMemo(() => (loaded[today] ?? NONE).filter((p) => p.time === time), [loaded, today, time])
  const trackReady = forTrack.every((d) => loaded[d])
  const known = trackReady ? forTrack.flatMap((d) => loaded[d]!) : NONE
  const past = useMemo(() => (selected === null ? NONE : trackUntil(known, selected, time)), [selected, time, trackReady, forTrack.join()])
  const future = useMemo(() => (selected === null || !revealed ? NONE : trackAfter(known, selected, time)), [selected, time, revealed, trackReady, forTrack.join()])

  useEffect(() => {
    if (!playing || !ready) return
    if (atEnd) { setPlaying(false); return }
    const timer = setTimeout(() => setAt((a) => (a.hour < 23 ? { ...a, hour: a.hour + 1 } : { day: a.day + 1, hour: 0 })), STEP_MS)
    return () => clearTimeout(timer)
  }, [playing, ready, atEnd, at])

  const choose = (t: number | null) => { setSelected(t); setRevealed(false) }
  const listed = [...ships].sort((a, b) => shipName(trips[a.trip]!).localeCompare(shipName(trips[b.trip]!)))
  const clock = `${String(at.hour).padStart(2, '0')}:00`

  return (
    <>
      <div className="controls">
        <button className="primary play" onClick={() => { if (atEnd) setAt({ day: 0, hour: 0 }); setPlaying(!playing) }}>{playing ? 'Pause' : 'Play'}</button>
        <label className="day">
          <span>Day</span>
          <select value={at.day} onChange={(e) => setAt({ ...at, day: Number(e.target.value) })}>
            {days.map((d, i) => <option key={d} value={i}>{formatDay(d)}</option>)}
          </select>
        </label>
        <label className="hour">
          <span>Time: <b>{clock} UTC</b></span>
          <input type="range" min={0} max={23} value={at.hour} aria-valuetext={`${clock} UTC`} onChange={(e) => setAt({ ...at, hour: Number(e.target.value) })} />
        </label>
      </div>
      {failed && <Failed what="this day's ships" retry={retry} />}
      <div className="layout">
        <div>
          <ShipMap portArea={index.port_area} ships={ships} trips={trips} selected={selected} past={past} future={future} onSelect={choose} />
          <ul className="legend">
            <li><i className="dot yes" />Expected within 48 h</li>
            <li><i className="dot" />Not expected</li>
            <li><i className="dot faded" />No message for over 3 h</li>
            <li><i className="area" />Port area</li>
          </ul>
        </div>
        <aside>
          <label className="choose">
            <span>{ready ? `${ships.length} ships at this time` : 'Loading this day…'}</span>
            <select value={selected !== null && ships.some((p) => p.trip === selected) ? selected : ''} disabled={!ready}
              onChange={(e) => choose(e.target.value === '' ? null : Number(e.target.value))}>
              <option value="">Choose a ship, or tap one</option>
              {listed.map((p) => <option key={p.trip} value={p.trip}>{shipName(trips[p.trip]!)}{p.yes ? ' (expected)' : ''}</option>)}
            </select>
          </label>
          {trip && ready && (
            <ShipPanel trip={trip} point={ships.find((p) => p.trip === selected) ?? null} revealed={revealed} trackLoading={!trackReady && !failed}
              onReveal={() => setRevealed(!revealed)} onClose={() => choose(null)} />
          )}
          <p className="soft">Cargo ships and tankers of 100 m or more. Only trips that began on or after 13 July are shown, so the first days look quieter. Positions update hourly. Not for navigation.</p>
        </aside>
      </div>
    </>
  )
}
