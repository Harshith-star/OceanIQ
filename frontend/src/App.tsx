import { useEffect, useState } from 'react'
import { MapPage } from './MapPage'
import { ResultsPage } from './ResultsPage'

const page = () => (window.location.hash === '#/results' ? 'results' : 'map')

export function App() {
  const [current, setCurrent] = useState(page)
  useEffect(() => {
    const change = () => { setCurrent(page()); window.scrollTo?.(0, 0) }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  return (
    <>
      <header className="top">
        <strong className="brand">OceanIQ</strong>
        <nav aria-label="Pages">
          <a href="#/map" aria-current={current === 'map' ? 'page' : undefined}>Map</a>
          <a href="#/results" aria-current={current === 'results' ? 'page' : undefined}>Results</a>
        </nav>
      </header>
      {current === 'map' ? <MapPage /> : <ResultsPage />}
    </>
  )
}

export function Failed({ what, retry }: { what: string; retry: () => void }) {
  return (
    <div className="notice error" role="alert">
      <span>Couldn't load {what}. Check your connection.</span>
      <button onClick={retry}>Try again</button>
    </div>
  )
}
