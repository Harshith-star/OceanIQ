import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { readFileSync } from 'node:fs'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { App } from '../src/App'
import { clearCache } from '../src/data'
import type { Point, Results } from '../src/types'

const drawn = vi.hoisted(() => ({ past: [] as Point[], future: [] as Point[] }))
vi.mock('../src/ShipMap', () => ({ ShipMap: (p: { past: Point[]; future: Point[] }) => { Object.assign(drawn, p); return <div>map</div> } })) // Leaflet needs a real browser

const read = (f: string) => readFileSync(`public/replay/${f}`, 'utf8')
const index = JSON.parse(read('index.json'))
const noon = (JSON.parse(read('2025-07-18.json')) as number[][]).filter((r) => r[1] === 12)
let asked: string[] = []
let broken = ''

beforeEach(() => {
  asked = []; broken = ''; clearCache(); window.location.hash = '#/map'
  vi.stubGlobal('fetch', async (url: string) => {
    const f = url.split('/').pop()!
    asked.push(f)
    return f === broken ? new Response('', { status: 500 }) : new Response(read(f))
  })
})
afterEach(cleanup)

async function choose(row: number[]) {
  render(<App />)
  await screen.findByText(`${noon.length} ships at this time`)
  fireEvent.change(screen.getByRole('combobox', { name: /ships at this time/ }), { target: { value: String(row[0]) } })
  return within(await screen.findByRole('region', { name: 'Selected ship' }))
}

it('labels the map as a replay and loads only one day', async () => {
  render(<App />)
  expect(screen.getByText('Historical replay, July 2025')).toBeTruthy()
  await screen.findByText(`${noon.length} ships at this time`)
  expect(asked).toEqual(['index.json', '2025-07-18.json'])
})

it('hides the outcome and the later track until asked', async () => {
  const row = noon.find((r) => r[8] === 1 && r[12] === 1 && index.trips[r[0]!].last > '2025-07-19')!
  const panel = await choose(row)
  const at = Date.parse('2025-07-18T12:00:00Z')
  await waitFor(() => expect(drawn.past.length).toBeGreaterThan(0))
  expect(drawn.past.every((p) => p.time <= at)).toBe(true)
  expect(drawn.future).toHaveLength(0)
  expect(panel.queryByText(/Entered after/)).toBeNull()
  fireEvent.click(panel.getByRole('button', { name: 'Show what happened' }))
  expect(panel.getByText(/Entered after/)).toBeTruthy()
  expect(panel.getByText(/Real arrival: \d+ July, \d\d:\d\d UTC/)).toBeTruthy()
  expect(panel.getByText(/^Model: Predicted/)).toBeTruthy()
  expect(panel.getByText(/^Baseline: /)).toBeTruthy()
  await waitFor(() => expect(drawn.future.length).toBeGreaterThan(0))
  expect(drawn.future.every((p) => p.time > at)).toBe(true)
})

it('shows no time when both answers are no', async () => {
  const panel = await choose(noon.find((r) => r[8] === 0 && r[10] === 0)!)
  expect(panel.getAllByText('Not expected within 48 h')).toHaveLength(2)
  expect(panel.queryByText(/In about/)).toBeNull()
  expect(panel.getByText('No arrival time is given beyond 48 h.')).toBeTruthy()
})

it('moves with the slider, and plays and pauses', async () => {
  render(<App />)
  await screen.findByText(`${noon.length} ships at this time`)
  fireEvent.change(screen.getByRole('slider'), { target: { value: '20' } })
  expect(screen.getByText('20:00 UTC')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Play' }))
  await screen.findByText('21:00 UTC', {}, { timeout: 2000 })
  fireEvent.click(screen.getByRole('button', { name: 'Pause' }))
  expect(screen.getByRole('button', { name: 'Play' })).toBeTruthy()
})

it.each([['index.json', '#/map'], ['2025-07-18.json', '#/map'], ['results.json', '#/results']])('shows an error for %s and recovers', async (file, hash) => {
  broken = file; window.location.hash = hash
  render(<App />)
  await screen.findByRole('alert')
  broken = ''
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
  await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
})

it('opens the results page from its own address, with the saved numbers', async () => {
  window.location.hash = '#/results'
  render(<App />)
  expect(screen.getByText(/Overall performance on all test ships/).textContent).toBe('Overall performance on all test ships. Use the Map for single ships.')
  const r: Results = JSON.parse(read('results.json'))
  for (const m of r.time.filter((x) => x.group === 'all')) expect(await screen.findByText(`${m.MAE.toFixed(2)} h`)).toBeTruthy()
  for (const m of r.time_bands.filter((x) => x.method === 'Random Forest')) expect(screen.getAllByText(m.MAE.toFixed(1)).length).toBeGreaterThan(0)
  expect(screen.getByText(/165 of 277 \(60%\)/)).toBeTruthy()
  expect(document.body.textContent).not.toMatch(/NaN|undefined|null/)
})
