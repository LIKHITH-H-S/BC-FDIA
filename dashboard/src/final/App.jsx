// The final research evaluation dashboard.
//
// This surface presents the frozen P17 312-configuration four-method experiment and nothing else. Every
// page obtains its evidence through src/final/lib/source.js, which reads the two final routes only, so no
// value from the superseded P5 experiment, the P14 aggregate, the M1-M8 ladder, the 12-feature GNN, the old
// trust engine, the old graph rule or the old capped aggregation can appear here.
//
// The historical surfaces are reachable from the sidebar and are labelled as historical there.
import React from 'react'
import { HashRouter, NavLink, Navigate, Route, Routes } from 'react-router-dom'

import Overview from './pages/Overview.jsx'
import Methods from './pages/Methods.jsx'
import Ablation from './pages/Ablation.jsx'
import Robustness from './pages/Robustness.jsx'
import ClientLevel from './pages/ClientLevel.jsx'
import Mechanism from './pages/Mechanism.jsx'
import FinalEvidence from './pages/FinalEvidence.jsx'
import Integrity from './pages/Integrity.jsx'

// Every page below stays routed and stays on disk. Only the method comparison is exposed in the
// navigation: the examiner-facing surface was reduced to that one section on request (UI, 2026-11-26).
// The others remain reachable by their own address, and no evidence, payload or route was removed.
const PAGES = [
  { path: 'overview', label: '1 · Research overview', el: <Overview />, shown: false },
  { path: 'methods', label: 'Method comparison', el: <Methods />, shown: true },
  { path: 'ablation', label: '3 · Ablation evidence', el: <Ablation />, shown: false },
  { path: 'robustness', label: '4 · Robustness', el: <Robustness />, shown: false },
  { path: 'client-level', label: '5 · Client-level GNN', el: <ClientLevel />, shown: false },
  { path: 'mechanism', label: '6 · Mechanism and rounds', el: <Mechanism />, shown: false },
  { path: 'final-evidence', label: '7 · Final test evidence', el: <FinalEvidence />, shown: false },
  { path: 'integrity', label: '8 · Ledger and integrity', el: <Integrity />, shown: false },
]

export default function App() {
  return (
    <div className="app">
      <HashRouter>
        <aside className="side">
          <div className="brand">Research evaluation</div>
          <div className="kind">frozen 312-configuration experiment</div>
          <nav>
            {PAGES.filter(p => p.shown).map(p => (
              <NavLink key={p.path} to={`/${p.path}`}
                className={({ isActive }) => (isActive ? 'sel' : '')}>{p.label}</NavLink>
            ))}
          </nav>
          <div className="other">
            <a href="/main.html">Live demonstration →</a>
          </div>
        </aside>
        <main>
          <Routes>
            <Route path="/" element={<Navigate to="/methods" replace />} />
            {PAGES.map(p => <Route key={p.path} path={`/${p.path}`} element={p.el} />)}
            <Route path="*" element={<Navigate to="/methods" replace />} />
          </Routes>
        </main>
      </HashRouter>
    </div>
  )
}
