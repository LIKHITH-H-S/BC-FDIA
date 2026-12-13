// Federated Training: the run's progress and what happens inside one round.
//
// The per-round list and the round-record card were removed from this page on request (UI, 2026-11-29).
// Both were one section: the card showed whichever round was selected in the list, so it had no selector
// of its own once the list went. No round data, no stored round record and no API route was touched --
// /api/demo/runs/<token>/rounds and /rounds/<n> still serve exactly what they served before.
import React from 'react'
import { Link } from 'react-router-dom'
import { Progress, useDemo } from '../../lib/DemoContext.jsx'

const ROUND_STAGES = ['Client local training', 'Model update', 'Trust analysis', 'Similarity / graph',
  'Detection', 'Decision', 'Trust-aware aggregation', 'Global model']

function RoundFlow({ active }) {
  return (
    <div className="flow">
      {ROUND_STAGES.map((s, i) => (
        <React.Fragment key={s}>
          {i > 0 && <div className="arrow">→</div>}
          <div className={'step' + (active ? '' : ' off')}>
            <div className="n">{i + 1}</div>{s}
          </div>
        </React.Fragment>
      ))}
    </div>
  )
}

export default function Training() {
  const d = useDemo()

  if (!d.result && !d.running) {
    return (
      <div className="card">
        <div className="hd"><b>Federated training</b></div>
        <div className="row">
          <span className="chip"><b>clients</b>{d.numClients ?? '—'}</span>
          <span className="chip"><b>rounds</b>{d.rounds ?? '—'}</span>
        </div>
        <p className="note">
          Each round every client trains locally on its own measurements and sends only its model update.
          The server scores each update before it contributes to the global model.
        </p>
        <RoundFlow active={false} />
        <div className="row" style={{ marginTop: '.8rem' }}>
          <Link to="/input"><button className="primary">Enter clients and start →</button></Link>
        </div>
      </div>
    )
  }

  return (
    <>
      <div className="card">
        <div className="hd">
          <b>Federated training</b>
          <span className="note">{d.result ? `${d.result.rounds} rounds completed` : 'in progress'}</span>
        </div>
        <Progress progress={d.result
          ? { round: d.result.rounds, rounds: d.result.rounds, status: 'done',
              elapsed_s: d.result.seconds }
          : d.progress} />
        <RoundFlow active />
        <p className="note">
          Trust, similarity, GNN inference and the decision all happen before aggregation, so a poisoned
          update is scored before it can influence the global model.
        </p>
      </div>

    </>
  )
}

