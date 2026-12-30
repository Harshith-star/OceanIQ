import type { Point, Trip } from './types'

export const HOUR = 3_600_000
export const STALE_HOURS = 3
export const YES_FROM = 0.31 // the frozen model's cut-off, rounded for display only; yes/no comes from the saved files
export const NOT_EXPECTED = 'Not expected within 48 h'

type Row = (number | null)[]

/** Column order is fixed by export_web.py and checked in the tests. */
export function toPoint(day: string, r: Row): Point {
  const n = (i: number) => r[i] as number
  return {
    trip: n(0), time: Date.parse(`${day}T00:00:00Z`) + n(1) * HOUR, lat: n(2), lon: n(3), speed: r[4] ?? null,
    distanceKm: n(5), messageAgeH: n(6), probability: n(7), yes: r[8] === 1, predictedH: n(9), ruleYes: r[10] === 1,
    baselineH: n(11), entered48h: r[12] == null ? null : r[12] === 1, actualH: r[13] ?? null,
  }
}

export const isStale = (p: Point) => p.messageAgeH > STALE_HOURS

/** The predicted hours only mean something if the ship is expected, so a "no" never shows a time. */
export const expectation = (yes: boolean, hours: number, now: number) =>
  yes ? `In about ${formatHours(hours)} (${formatTime(now + hours * HOUR)})` : NOT_EXPECTED

/** Positions known at the slider time. Nothing later is returned. */
export const trackUntil = (points: Point[], trip: number, time: number) =>
  points.filter((p) => p.trip === trip && p.time <= time).sort((a, b) => a.time - b.time)

export const trackAfter = (points: Point[], trip: number, time: number) =>
  points.filter((p) => p.trip === trip && p.time > time).sort((a, b) => a.time - b.time)

/** Days needed for a ship's track: up to now, or to the end once the outcome is shown. */
export function trackDays(days: string[], trip: Trip, today: string, revealed: boolean): string[] {
  const from = trip.first.slice(0, 10)
  const to = revealed && trip.last.slice(0, 10) > today ? trip.last.slice(0, 10) : today
  return days.filter((d) => d >= from && d <= to)
}

export interface OutcomeText { title: string; detail: string }

export function outcomeText(trip: Trip, p: Point): OutcomeText {
  if (p.entered48h === null)
    return { title: 'Outcome unknown', detail: 'The data ended, or the signal was lost, before we could tell whether it entered within 48 h.' }
  if (trip.entered) {
    const hours = (Date.parse(trip.entered) - p.time) / HOUR
    const when = formatTime(Date.parse(trip.entered))
    return p.entered48h
      ? { title: `Entered after ${formatHours(hours)}`, detail: `Real arrival: ${when}.` }
      : { title: `Entered later, after ${formatHours(hours)}`, detail: `Real arrival: ${when}, more than 48 h after this moment.` }
  }
  if (trip.outcome === 'unknown')
    return { title: 'Outcome unknown', detail: 'It was still outside the port area 48 h later, but the data ended, or the signal was lost, before we could see whether it arrived.' }
  return { title: 'Did not arrive', detail: 'Its signal ended outside the port area, and it was not seen in port in the next 72 h.' }
}

export function errorText(predicted: number, actual: number): string {
  const e = predicted - actual
  return Math.abs(e) < 0.05 ? 'Predicted the right time' : `Predicted ${formatHours(Math.abs(e))} too ${e < 0 ? 'early' : 'late'}`
}

/** How one method did for a ship that arrived. Null when it did not arrive or we cannot tell. */
export function verdict(trip: Trip, p: Point, yes: boolean, predicted: number): string | null {
  if (!trip.entered || p.entered48h === null) return null
  if (yes) return errorText(predicted, (Date.parse(trip.entered) - p.time) / HOUR)
  return p.entered48h ? 'Missed this arrival' : 'Right that it would not enter within 48 h'
}

export const formatHours = (h: number) => (h < 1 ? `${Math.round(h * 60)} min` : `${h.toFixed(1)} h`)

export function formatTime(ms: number) {
  const d = new Date(ms)
  const day = d.toLocaleDateString('en-GB', { timeZone: 'UTC', day: 'numeric', month: 'long' })
  return `${day}, ${d.toISOString().slice(11, 16)} UTC`
}

export const formatDay = (day: string) =>
  new Date(`${day}T00:00:00Z`).toLocaleDateString('en-GB', { timeZone: 'UTC', weekday: 'short', day: 'numeric', month: 'long' })

export const shipName = (t: Trip) => t.name ?? `Ship ${t.mmsi}`
export const shipType = (code: number) => (code >= 80 ? 'Tanker' : 'Cargo ship')
