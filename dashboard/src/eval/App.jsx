// Research evaluation: the performance of the combined proposed model, and nothing after it.
//
// The per-method comparison pages, the research findings, the scenario, partition, scale, shifted, ablation
// and sensitivity analyses, the GNN curves and the exports were all here to compare M1-M8 against each
// other. They are no longer part of the user-facing evaluation, so neither the pages nor their navigation
// entries remain. The stored experiment artifacts and every evaluation API endpoint are untouched.
import React from 'react'
import { useApi } from '../lib/api.js'
import HistoricalNotice from './HistoricalNotice.jsx'
import Performance from './pages/Performance.jsx'

export default function App() {
  const health = useApi('/api/health')
  return (
    <div className="app">
      <aside className="side">
        <div className="brand">Historical Evaluation — Superseded Architecture</div>
        <div className="kind">model performance · not the final research result</div>
        <HistoricalNotice />
        <div className="other">
          <a href="/main.html">Main system dashboard →</a>
          {health.data && (
            <div className="note" style={{ marginTop: '.5rem' }}>
              {health.data.p5_runs_indexed} experiment runs · {health.data.p6_ledgers} ledgers
            </div>
          )}
        </div>
      </aside>
      <main>
        <Performance />
      </main>
    </div>
  )
}
