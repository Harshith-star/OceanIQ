import L from 'leaflet'
import { useEffect, useRef, useState } from 'react'
import { isStale, shipName } from './logic'
import type { Point, Trip } from './types'

const YES = '#257de0'
const NO = '#5f6b76'
const INK = '#14212b'

interface Props {
  portArea: [number, number][]
  ships: Point[]
  trips: Trip[]
  selected: number | null
  past: Point[]
  future: Point[]
  onSelect: (trip: number) => void
}

export function ShipMap({ portArea, ships, trips, selected, past, future, onSelect }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const layers = useRef<{ map: L.Map; ships: L.LayerGroup; track: L.LayerGroup } | null>(null)
  const select = useRef(onSelect)
  select.current = onSelect
  const [tilesFailed, setTilesFailed] = useState(false)

  useEffect(() => {
    // SVG, not canvas: browsers can clear a canvas when memory is low, and Leaflet then draws every ship in the wrong place
    const map = L.map(box.current!, { renderer: L.svg(), minZoom: 4, maxZoom: 13 })
    map.fitBounds([[29, -125.5], [38.5, -114.5]])
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).on('tileerror', () => setTilesFailed(true)).on('tileload', () => setTilesFailed(false)).addTo(map)
    L.polygon(portArea, { color: INK, weight: 2, dashArray: '5 4', fillColor: INK, fillOpacity: 0.12, interactive: false })
      .bindTooltip('Port area', { permanent: true, direction: 'bottom', offset: [0, 14], className: 'port' }).addTo(map)
    layers.current = { map, track: L.layerGroup().addTo(map), ships: L.layerGroup().addTo(map) }
    const resize = new ResizeObserver(() => map.invalidateSize())
    resize.observe(box.current!)
    return () => { resize.disconnect(); map.remove(); layers.current = null }
  }, [portArea])

  useEffect(() => {
    const track = layers.current?.track
    if (!track) return
    track.clearLayers()
    const line = (p: Point[], options: L.PolylineOptions) =>
      p.length > 1 && L.polyline(p.map((x) => [x.lat, x.lon] as [number, number]), { interactive: false, ...options }).addTo(track).bringToBack()
    line(past, { color: INK, weight: 3 })
    line(future.length ? [...past.slice(-1), ...future] : [], { color: INK, weight: 3, dashArray: '3 7' })
  }, [past, future])

  useEffect(() => {
    const group = layers.current?.ships
    if (!group) return
    group.clearLayers()
    // unseen circles below the dots, so small dots are easy to tap
    for (const p of ships) L.circleMarker([p.lat, p.lon], { radius: 15, stroke: false, fillOpacity: 0 }).on('click', () => select.current(p.trip)).addTo(group)
    for (const p of [...ships].sort((a, b) => Number(a.yes) - Number(b.yes))) {
      const at: [number, number] = [p.lat, p.lon]
      const fade = isStale(p) ? 0.35 : 1
      const dot = L.circleMarker(at, {
        radius: 7, weight: 2, opacity: fade, color: p.yes ? '#ffffff' : NO, fillColor: p.yes ? YES : '#ffffff', fillOpacity: fade, className: 'ship',
      }).addTo(group)
      dot.on('click', () => select.current(p.trip))
      if (isStale(p)) dot.bindTooltip(`${Math.floor(p.messageAgeH)} h ago`, { permanent: true, direction: 'right', offset: [6, 0], className: 'age' })
      else dot.bindTooltip(shipName(trips[p.trip]!), { direction: 'top', offset: [0, -6] })
      if (p.trip === selected) L.circleMarker(at, { radius: 13, weight: 3, color: INK, fill: false, interactive: false }).addTo(group)
    }
  }, [ships, trips, selected])

  return (
    <div className="map-box">
      <div ref={box} className="map" role="application" aria-label="Map of ships. Use the ship list to choose one without the map." />
      {tilesFailed && <p className="map-note" role="status">The background map isn't loading. Ship positions still work.</p>}
    </div>
  )
}
