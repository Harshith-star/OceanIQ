import { expectation, formatHours, formatTime, isStale, outcomeText, shipName, shipType, verdict, YES_FROM } from './logic'
import type { Point, Trip } from './types'

interface Props { trip: Trip; point: Point | null; revealed: boolean; trackLoading: boolean; onReveal: () => void; onClose: () => void }

export function ShipPanel({ trip, point: p, revealed, trackLoading, onReveal, onClose }: Props) {
  return (
    <section className="panel" aria-label="Selected ship">
      <div className="panel-head">
        <div>
          <h2>{shipName(trip)}</h2>
          <p className="soft">{shipType(trip.type)}, {trip.length} m, MMSI {trip.mmsi}</p>
        </div>
        <button className="quiet" onClick={onClose}>Close</button>
      </div>
      {!p ? <p>This ship isn't on the map at this time. Move the slider to find it.</p> : (
        <>
          {isStale(p) && <p className="notice">Last message {formatHours(p.messageAgeH)} ago. This is its last known position.</p>}
          <dl className="facts">
            <div><dt>Distance to port area</dt><dd>{Math.round(p.distanceKm)} km</dd></div>
            <div><dt>Speed</dt><dd>{p.speed === null ? 'Not reported' : `${p.speed.toFixed(1)} knots`}</dd></div>
          </dl>
          <div className={`forecast ${p.yes ? 'yes' : ''}`}>
            <h3>Model prediction</h3>
            <p className="big">{expectation(p.yes, p.predictedH, p.time)}</p>
            {!p.yes && <p>No arrival time is given beyond 48 h.</p>}
            <p className="soft">Chance of entering within 48 h: {percent(p.probability)}. The model says yes from {percent(YES_FROM)}.</p>
          </div>
          <div className="forecast">
            <h3>Simple baseline</h3>
            <p className="big">{expectation(p.ruleYes, p.baselineH, p.time)}</p>
            <p className="soft">Course rule, then the usual time from this distance</p>
          </div>
          {(p.yes || p.ruleYes) && <p className="soft">Hours assume the ship does enter within 48 h.</p>}
          <button className="primary" aria-expanded={revealed} onClick={onReveal}>{revealed ? 'Hide what happened' : 'Show what happened'}</button>
          {revealed && <Outcome trip={trip} point={p} />}
          {trackLoading && <p className="soft" role="status">Loading track…</p>}
        </>
      )}
    </section>
  )
}

const percent = (x: number) => (x < 0.01 ? 'under 1%' : x > 0.99 ? 'over 99%' : `${Math.round(100 * x)}%`)

function Outcome({ trip, point: p }: { trip: Trip; point: Point }) {
  const o = outcomeText(trip, p)
  const model = verdict(trip, p, p.yes, p.predictedH)
  const baseline = verdict(trip, p, p.ruleYes, p.baselineH)
  return (
    <div className="outcome" role="status">
      <h3>What happened</h3>
      <p className="big">{o.title}</p>
      <p>{o.detail}</p>
      {model && <ul><li>Model: {model}</li><li>Baseline: {baseline}</li></ul>}
      <p className="soft">Seen on the map until {formatTime(Date.parse(trip.last))}. The dashed line is the track after the slider time.</p>
    </div>
  )
}
