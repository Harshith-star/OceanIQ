export type Outcome = 'arrived' | 'did_not_arrive' | 'unknown'

export interface Trip {
  id: number
  mmsi: number
  name: string | null
  type: number
  length: number
  first: string // first and last hour on the map
  last: string
  outcome: Outcome
  entered: string | null
}

export interface ReplayIndex {
  days: string[]
  fields: string[]
  port_area: [number, number][]
  trips: Trip[]
}

/** One ship at one whole hour. */
export interface Point {
  trip: number // position in ReplayIndex.trips
  time: number // milliseconds, UTC
  lat: number
  lon: number
  speed: number | null
  distanceKm: number
  messageAgeH: number
  probability: number
  yes: boolean
  predictedH: number
  ruleYes: boolean
  baselineH: number
  entered48h: boolean | null // null = unknown
  actualH: number | null
}

export interface TimeRow { group: string; method: string; trips: number; points: number; MAE: number; median_error: number; within_1h: number; within_3h: number }
export interface BandRow extends Omit<TimeRow, 'group'> { band_km: string }
export interface ArrivalRow { group: string; method: string; trips: number; precision: number; recall: number; F1: number; PR_AUC?: number }
export interface TimeDifference { group: string; minus: string; MAE_difference: number; low: number; high: number }
export interface ArrivalDifference { group: string; measure: string; difference: number; low: number; high: number }
export interface ShapRow { feature: string; mean_size: number; higher_value_pushes: number }
export interface Results {
  time: TimeRow[]
  time_bands: BandRow[]
  time_difference: TimeDifference[]
  arrival: ArrivalRow[]
  arrival_difference: ArrivalDifference[]
  real_use: Record<string, number>
  compare: { measure: string; validation: number | null; test: number }[]
  shap: Record<string, ShapRow[]>
}
