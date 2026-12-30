import type { ReactNode } from 'react'
import { Failed } from './App'
import { useJson } from './data'
import type { Results } from './types'

const MEDIAN = 'training median by distance'
const SWITCHED = 'speed near, median far'
const RF = 'Random Forest'
const XGB = 'XGBoost'
const RULE = 'course rule'

const FEATURES: Record<string, string> = {
  speed_estimate: 'Distance ÷ speed', distance_km: 'Distance to port area', course_off_port: 'Course vs port direction', speed: 'Current speed',
  length: 'Ship length', draft: 'Draft', recently_left_port: 'Recently left LA/LB', speed_avg_1h: 'Average speed, 1 h', status: 'Navigation status',
  hours_since_message: 'Hours since last message', speed_change_3h: 'Speed change, 3 h',
}

export function ResultsPage() {
  const { data, failed, retry } = useJson<Results>('results.json')
  return (
    <main className="results">
      <h1>How well did it work?</h1>
      <p>Overall performance on all test ships. Use the <a href="#/map">Map</a> for single ships.</p>
      {failed ? <Failed what="the results" retry={retry} /> : data ? <Report r={data} /> : <p className="notice" role="status">Loading results…</p>}
    </main>
  )
}

function Bar({ value, max, text, ml }: { value: number; max: number; text: string; ml?: boolean }) {
  return <span className="bar"><i className={ml ? 'ml' : ''} style={{ width: `${(100 * value) / max}%` }} /><b>{text}</b></span>
}

function Table({ head, rows, caption }: { head: string[]; rows: ReactNode[][]; caption: string }) {
  return (
    <div className="scroll">
      <table>
        <caption>{caption}</caption>
        <thead><tr>{head.map((h) => <th key={h} scope="col">{h}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, k) => (k ? <td key={k}>{c}</td> : <th key={k} scope="row">{c}</th>))}</tr>)}</tbody>
      </table>
    </div>
  )
}

const bandName = (b: string) => { const [a, z] = b.replace(/[[)]/g, '').split(', '); return z === '1100' ? `${a}+ km` : `${a}–${z} km` }
const pct = (x: number) => `${Math.round(100 * x)}%`

function Report({ r }: { r: Results }) {
  const time = (method: string, group = 'all') => r.time.find((x) => x.method === method && x.group === group)!
  const arrival = (method: string, group = 'all') => r.arrival.find((x) => x.method === method && x.group === group)!
  const band = (method: string) => r.time_bands.filter((x) => x.method === method)
  const [model, median, rule, xgb] = [time(RF), time(MEDIAN), arrival(RULE), arrival(XGB)]
  const gap = r.time_difference.find((x) => x.group === 'all' && x.minus === MEDIAN)!
  const f1 = r.arrival_difference.find((x) => x.group === 'all' && x.measure === 'F1')!
  const stopped = r.time_difference.find((x) => x.group === 'stopped' && x.minus === MEDIAN)!
  const maxBand = Math.max(...band(MEDIAN).map((x) => x.MAE))
  const near = { rf: band(RF)[0]!, speed: band(SWITCHED)[0]! }
  const change = r.compare.find((x) => x.measure === `time MAE, ${RF}`)!
  const use = r.real_use
  const flagged = pct(use.trips_entered! / use.trips_yes!)

  return (
    <>
      <p className="lead">One final test on 13–26 July 2025, run once with the models frozen beforehand. Both models clearly beat simple rules.</p>
      <div className="cards">
        <div><h2>Hours until entry</h2><p className="huge">{model.MAE.toFixed(1)} h</p><p>average error, against {median.MAE.toFixed(1)} h for the baseline</p></div>
        <div><h2>Enters within 48 h?</h2><p className="huge">{pct(xgb.precision)}</p><p>of “yes” answers right, against {pct(rule.precision)} for the baseline</p></div>
      </div>
      <p className="notice">Time error covers only ships that really entered within 48 hours. Arrival scores give every trip equal weight.</p>

      <section>
        <h2>Model against baselines: hours until entry</h2>
        <Table caption={`${model.trips} trips that entered within 48 h`} head={['Method', 'Average error', 'Median error', 'Within 1 h', 'Within 3 h']}
          rows={[[MEDIAN, 'Usual time from this distance'], [SWITCHED, 'Distance ÷ speed when near, usual time when far'], [RF, 'Random Forest (model)']].map(([m, name]) => {
            const x = time(m!)
            return [name, `${x.MAE.toFixed(2)} h`, `${x.median_error.toFixed(2)} h`, `${x.within_1h.toFixed(0)}%`, `${x.within_3h.toFixed(0)}%`]
          })} />
        <p>The model cut the average error by {(-gap.MAE_difference).toFixed(1)} hours (95% interval {(-gap.high).toFixed(1)} to {(-gap.low).toFixed(1)}).</p>
      </section>

      <section>
        <h2>Average error by distance</h2>
        <p className="key"><i /> Baseline: usual time from this distance <i className="ml" /> Random Forest</p>
        <Table caption="Average error in hours. Shorter is better." head={['Distance to port', 'Error']}
          rows={band(MEDIAN).map((b, i) => [bandName(b.band_km), <>
            <Bar value={b.MAE} max={maxBand} text={b.MAE.toFixed(1)} /><Bar ml value={band(RF)[i]!.MAE} max={maxBand} text={band(RF)[i]!.MAE.toFixed(1)} /></>])} />
      </section>

      <section>
        <h2>Will it enter within 48 hours?</h2>
        <p className="key"><i /> Baseline: course rule <i className="ml" /> XGBoost</p>
        <Table caption={`${xgb.trips} trips with a known outcome. Longer is better.`} head={['Measure', 'Score']}
          rows={([['Precision: a “yes” is right', 'precision'], ['Recall: arrivals that got a “yes”', 'recall']] as const).map(([name, k]) => [name, <>
            <Bar value={rule[k]} max={1} text={pct(rule[k])} /><Bar ml value={xgb[k]} max={1} text={pct(xgb[k])} /></>])} />
        <Table caption="F1 combines precision and recall. 1 is perfect." head={['Ships', 'Course rule F1', 'XGBoost F1', 'XGBoost PR-AUC']}
          rows={([['all', 'All'], ['moving', 'Moving'], ['stopped', 'Stopped'], ['new ships', 'Never seen in training']] as const).map(([g, name]) =>
            [name, arrival(RULE, g).F1.toFixed(2), arrival(XGB, g).F1.toFixed(2), arrival(XGB, g).PR_AUC!.toFixed(2)])} />
        <p>Overall F1 rose by {f1.difference.toFixed(2)} (95% interval {f1.low.toFixed(2)} to {f1.high.toFixed(2)}).</p>
        <p>Counting each ship trip the model ever said “yes” to, {use.trips_entered} of {use.trips_yes} ({flagged}) entered within 48 hours of a “yes”.</p>
      </section>

      <section>
        <h2>What drives the predictions</h2>
        <div className="two">
          <Shap title="Hours until entry" note="XGBoost, average effect in hours" rows={r.shap['time XGBoost']!} scale={1} />
          <Shap title="Enters within 48 h?" note="Random Forest, average effect in % points" rows={r.shap['arrival Random Forest']!} scale={100} />
        </div>
        <p className="soft">SHAP values, measured on validation (6–12 July) with the model that did best in training cross-validation for each question. The final models are the other way round: Random Forest for time and XGBoost for arrival.</p>
      </section>

      <section>
        <h2>Limitations</h2>
        <ul>
          <li><b>Summer only.</b> Eight weeks at one port. Storms, other seasons and heavy congestion are untested.</li>
          <li><b>False alarms.</b> {pct(1 - use.trips_entered! / use.trips_yes!)} of the trips it flagged did not enter within 48 hours of a “yes”.</li>
          <li><b>Stops on the way.</b> The biggest errors came from ships that stopped at another port or waited offshore first.</li>
          <li><b>Stopped ships.</b> The time improvement isn't proven for them (95% interval {(-stopped.high).toFixed(1)} to {(-stopped.low).toFixed(1)} hours).</li>
          <li><b>Very close to port.</b> Within 50 km, distance ÷ speed has a slightly better median error ({near.speed.median_error.toFixed(2)} h against {near.rf.median_error.toFixed(2)} h).</li>
          <li><b>Harder than validation.</b> The average time error rose from {change.validation!.toFixed(1)} to {change.test.toFixed(1)} hours.</li>
          <li><b>Not live.</b> NOAA publishes this data months later, after some corrections.</li>
        </ul>
      </section>
      <p className="soft">Ship positions: NOAA Office for Coastal Management, MarineCadastre.gov, from the U.S. Coast Guard's Nationwide AIS. Not affiliated with or endorsed by NOAA. Not for navigation.</p>
    </>
  )
}

function Shap({ title, note, rows, scale }: { title: string; note: string; rows: Results['shap'][string]; scale: number }) {
  const top = rows.slice(0, 7)
  return (
    <div>
      <h3>{title}</h3>
      <Table caption={note} head={['Feature', 'Effect']}
        rows={top.map((x) => [FEATURES[x.feature] ?? x.feature, <Bar ml value={x.mean_size} max={top[0]!.mean_size} text={(x.mean_size * scale).toFixed(1)} />])} />
    </div>
  )
}
