import { readdirSync, readFileSync, statSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { errorText, expectation, isStale, NOT_EXPECTED, outcomeText, toPoint, trackAfter, trackDays, trackUntil, verdict, YES_FROM } from '../src/logic'
import type { Point, ReplayIndex, Results, Trip } from '../src/types'

const dir = 'public/replay/'
const read = (f: string) => JSON.parse(readFileSync(dir + f, 'utf8'))
const index: ReplayIndex = read('index.json')
const all: Point[] = index.days.flatMap((d) => read(`${d}.json`).map((r: number[]) => toPoint(d, r)))
const point = (over: Partial<Point> = {}): Point => ({ ...all[0]!, entered48h: false, actualH: null, ...over })
const trip = (over: Partial<Trip> = {}): Trip => ({ ...index.trips[0]!, outcome: 'did_not_arrive', entered: null, ...over })

describe('saved files', () => {
  it('have the columns the app expects, and stay under 15 MB', () => {
    expect(index.fields).toEqual(['trip', 'hour', 'lat', 'lon', 'speed', 'distance_km', 'message_age_h', 'probability', 'yes', 'predicted_h', 'rule_yes', 'baseline_h', 'entered_48h', 'actual_h'])
    expect(readdirSync(dir).reduce((s, f) => s + statSync(dir + f).size, 0)).toBeLessThan(15e6)
    expect(index.days).toHaveLength(14)
  })
  it('hold every test point, with one position per ship and hour', () => {
    expect(all).toHaveLength(43342)
    expect(new Set(all.map((p) => `${p.trip} ${p.time}`)).size).toBe(all.length)
    expect(all.every((p) => index.trips[p.trip] && Math.abs(p.lat) <= 90 && p.lon < 0)).toBe(true)
  })
  it('agree with the yes cut-off shown', () => {
    const frozen = JSON.parse(readFileSync('../freeze.json', 'utf8')).arrival_threshold
    expect(YES_FROM).toBe(Number(frozen.toFixed(2)))
    expect(all.every((p) => p.yes === p.probability >= frozen || Math.abs(p.probability - frozen) < 1e-5)).toBe(true)
  })
  it('give the final test counts', () => {
    const results: Results = read('results.json')
    const yes = all.filter((p) => p.yes && p.entered48h !== null)
    expect(yes).toHaveLength(results.real_use.points_yes!)
    expect(new Set(yes.filter((p) => p.entered48h).map((p) => p.trip)).size).toBe(results.real_use.trips_entered)
  })
})

describe('prediction text', () => {
  it('never gives a time when the answer is no', () => {
    const now = Date.parse('2025-07-18T18:00:00Z')
    expect(expectation(false, 22.9, now)).toBe(NOT_EXPECTED)
    expect(expectation(true, 22.9, now)).toBe('In about 22.9 h (19 July, 16:54 UTC)')
  })
  it('says how far off the time was', () => {
    expect(errorText(5, 8)).toBe('Predicted 3.0 h too early')
    expect(errorText(8, 5)).toBe('Predicted 3.0 h too late')
  })
  it('fades a ship only after 3 hours without a message', () => {
    expect([2.9, 3, 3.1].map((messageAgeH) => isStale(point({ messageAgeH })))).toEqual([false, false, true])
  })
})

describe('track', () => {
  const at = Date.parse('2025-07-18T12:00:00Z')
  it('never holds a position after the slider time', () => {
    for (const t of new Set(all.filter((p) => p.time === at).map((p) => p.trip))) {
      const past = trackUntil(all, t, at)
      expect(past.at(-1)!.time).toBe(at)
      expect(trackAfter(all, t, at).every((p) => p.time > at)).toBe(true)
    }
  })
  it('asks for later days only after the outcome is shown', () => {
    const t = trip({ first: '2025-07-15T03:00Z', last: '2025-07-20T09:00Z' })
    expect(trackDays(index.days, t, '2025-07-17', false)).toEqual(['2025-07-15', '2025-07-16', '2025-07-17'])
    expect(trackDays(index.days, t, '2025-07-17', true).at(-1)).toBe('2025-07-20')
  })
})

describe('outcome', () => {
  it('calls unknown outcomes unknown, never "did not arrive"', () => {
    expect(outcomeText(trip({ outcome: 'unknown' }), point({ entered48h: null })).title).toBe('Outcome unknown')
    expect(outcomeText(trip({ outcome: 'unknown' }), point({ entered48h: false })).title).toBe('Outcome unknown')
    for (const p of all) {
      const t = index.trips[p.trip]!
      const { title } = outcomeText(t, p)
      if (title === 'Did not arrive' && (t.outcome !== 'did_not_arrive' || p.entered48h === null)) throw new Error(`trip ${t.id}`)
      if (p.actualH !== null && !title.startsWith('Entered after')) throw new Error(`trip ${t.id} entered but says ${title}`)
    }
  })
  it('gives an error only for ships that arrived, matching the saved hours', () => {
    const p = point({ entered48h: true, actualH: 10 })
    const arrived = trip({ outcome: 'arrived', entered: new Date(p.time + 10 * 3.6e6).toISOString() })
    expect(verdict(arrived, p, true, 6.9)).toBe('Predicted 3.1 h too early')
    expect(verdict(arrived, p, false, 6.9)).toBe('Missed this arrival')
    expect(verdict(trip(), p, true, 6.9)).toBeNull()
    expect(verdict(arrived, { ...p, entered48h: null }, true, 6.9)).toBeNull()
    for (const q of all) if (q.actualH !== null) expect(Math.abs((Date.parse(index.trips[q.trip]!.entered!) - q.time) / 3.6e6 - q.actualH)).toBeLessThan(0.001)
  })
  it('separates entering within 48 h from entering later', () => {
    const p = point({ entered48h: true, actualH: 10 })
    const after = (h: number) => trip({ outcome: 'arrived', entered: new Date(p.time + h * 3.6e6).toISOString() })
    expect(outcomeText(after(10), p).title).toBe('Entered after 10.0 h')
    expect(outcomeText(after(60), { ...p, entered48h: false, actualH: null }).title).toBe('Entered later, after 60.0 h')
  })
})
