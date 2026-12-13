// Main application. The demonstration pages are the primary, user-facing product: they carry no status box,
// no endpoint labels and no research disclaimer, and each one begins with its own content. Two groups:
//   * the demonstration flow (P9): seven sections an examiner walks through, driven by /api/demo
//   * stored run detail: the per-run technical views over the earlier stored artifacts. Their routes are
//     kept registered so nothing is deleted, but they are no longer reachable from the navigation: they
//     belong to the superseded architecture and must not be read as the project's research result. The
//     research evaluation link points at /final.html, the frozen final experiment.
import React from 'react'
import { HashRouter, NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { RunPicker, RunProvider } from '../lib/RunContext.jsx'
import { DemoProvider } from '../lib/DemoContext.jsx'

import DemoOverview from '../demo/pages/Overview.jsx'
import ClientInput from '../demo/pages/ClientInput.jsx'
import Training from '../demo/pages/Training.jsx'
import TrustGnn from '../demo/pages/TrustGnn.jsx'
import DemoAggregation from '../demo/pages/Aggregation.jsx'
import DemoBlockchain from '../demo/pages/Blockchain.jsx'
import FinalResult from '../demo/pages/FinalResult.jsx'

import Overview from './pages/Overview.jsx'
import Workflow from './pages/Workflow.jsx'
import Rounds from './pages/Rounds.jsx'
import Trust from './pages/Trust.jsx'
import Coordination from './pages/Coordination.jsx'
import Gnn from './pages/Gnn.jsx'
import Decision from './pages/Decision.jsx'
import Blockchain from './pages/Blockchain.jsx'
import WhatIf from './pages/WhatIf.jsx'

// The demonstration flow, in the order an examiner follows it.
const DEMO = [
  ['', '1. Overview', DemoOverview],
  ['input', '2. Client input', ClientInput],
  ['training', '3. Federated training', Training],
  ['detection', '4. Trust & graph', TrustGnn],
  ['aggregation', '5. Aggregation', DemoAggregation],
  ['blockchain', '6. Blockchain', DemoBlockchain],
  ['result', '7. Final result', FinalResult],
]

// The stored-run views. Unchanged pages over the stored artifacts; reachable, but out of the demo path.
const STORED = [
  ['stored', 'Run overview', Overview],
  ['stored/workflow', 'FL workflow', Workflow],
  ['stored/rounds', 'Rounds', Rounds],
  ['stored/trust', 'Clients / trust', Trust],
  ['stored/coordination', 'Similarity / coordination', Coordination],
  ['stored/gnn', 'GNN detection', Gnn],
  ['stored/decision', 'Decision / aggregation', Decision],
  ['stored/blockchain', 'Blockchain ledger', Blockchain],
  ['stored/whatif', 'What-if', WhatIf],
]

function ContextBar() {
  const { pathname } = useLocation()
  // The run picker belongs to the stored-run research views. The demonstration pages carry no status box:
  // each one starts directly with its own content.
  if (!pathname.startsWith('/stored')) return null
  return <div className="card" style={{ marginBottom: '.9rem' }}><RunPicker /></div>
}

export default function App() {
  return (
    <RunProvider>
      <DemoProvider>
        <HashRouter>
          <div className="app">
            <aside className="side">
              <div className="brand">Smart grid FDIA detection</div>
              <div className="kind">demonstration</div>
              <nav>
                {DEMO.map(([p, label]) => (
                  <NavLink key={p} to={'/' + p} end={p === ''}
                           className={({ isActive }) => (isActive ? 'active' : '')}>{label}</NavLink>
                ))}
              </nav>
              <div className="other">
                <a className="evallink" href="/final.html">Research evaluation →</a>
                <div className="note">
                  The frozen 312-configuration experiment on this architecture: the four evaluated
                  methods, the ablation evidence and the final test results.
                </div>
              </div>
            </aside>
            <main>
              <ContextBar />
              <Routes>
                {DEMO.map(([p, , C]) => <Route key={p} path={'/' + p} element={<C />} />)}
                {STORED.map(([p, , C]) => <Route key={p} path={'/' + p} element={<C />} />)}
                <Route path="*" element={<Navigate to="/" replace />} />
              </Routes>
            </main>
          </div>
        </HashRouter>
      </DemoProvider>
    </RunProvider>
  )
}
