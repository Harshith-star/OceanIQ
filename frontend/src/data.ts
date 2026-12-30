import { useCallback, useEffect, useState } from 'react'
import { toPoint } from './logic'
import type { Point } from './types'

const cache = new Map<string, Promise<unknown>>()
export const clearCache = () => cache.clear()

/** Fetch a saved file once. A failed request is forgotten, so "Try again" really tries again. */
export function loadJson<T>(name: string): Promise<T> {
  let p = cache.get(name)
  if (!p) {
    p = fetch(`${import.meta.env.BASE_URL}replay/${name}`).then((r) => {
      if (!r.ok) throw new Error(`${name}: ${r.status}`)
      return r.json()
    })
    cache.set(name, p)
    p.catch(() => cache.delete(name))
  }
  return p as Promise<T>
}

export function useJson<T>(name: string) {
  const [data, setData] = useState<T | null>(null)
  const [failed, setFailed] = useState(false)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    let current = true
    setFailed(false)
    loadJson<T>(name).then((d) => current && setData(d), () => current && setFailed(true))
    return () => { current = false }
  }, [name, attempt])
  return { data, failed, retry: useCallback(() => setAttempt((n) => n + 1), []) }
}

/** Points for the wanted days, fetched one day at a time in the order given. */
export function useDays(wanted: string[]) {
  const [loaded, setLoaded] = useState<Record<string, Point[]>>({})
  const [failed, setFailed] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const next = wanted.find((d) => !loaded[d])
  useEffect(() => {
    setFailed(false)
    if (!next) return
    let current = true
    loadJson<(number | null)[][]>(`${next}.json`).then(
      (rows) => current && setLoaded((all) => ({ ...all, [next]: rows.map((r) => toPoint(next, r)) })),
      () => current && setFailed(true),
    )
    return () => { current = false }
  }, [next, attempt])
  return { loaded, failed, retry: useCallback(() => setAttempt((n) => n + 1), []) }
}
