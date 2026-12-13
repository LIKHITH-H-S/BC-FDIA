// Page 5 — the client-level GNN attribution, kept apart from record-level FDIA detection.
//
// A persistent banner says what the unit is, because mixing these numbers with the record-level ones would
// misstate the result. The limitations are part of the page, not an appendix: coordinated scenarios, larger
// K, the uneven operating point and the configurations where the detector flags nobody at all.
import React from 'react'
import { Card, Panel, Val } from '../../lib/ui.jsx'
import { useFinalEvidence } from '../lib/source.js'
import EvidenceSource from './EvidenceSource.jsx'

function GnnTable({ groups, label }) {
  if (!groups) return null
  return (
    <table>
      <thead>
        <tr><th>{label}</th><th>n</th><th>Accuracy</th><th>Precision</th><th>Recall</th>
          <th>F1 (defined)</th><th>F1 (0 if silent)</th><th>Silent</th></tr>
      </thead>
      <tbody>
        {Object.entries(groups).map(([g, v]) => (
          <tr key={g}>
            <td>{g}</td><td className="note">{v.configurations}</td>
            <td><Val value={v.accuracy?.mean} digits={4} /></td>
            <td><Val value={v.precision?.mean} digits={4} /></td>
            <td><Val value={v.recall?.mean} digits={4} /></td>
            <td><Val value={v.f1?.mean} digits={4} /></td>
            <td><Val value={v.f1_with_zero_for_silent_detector?.mean} digits={4} /></td>
            <td className="note">{v.silent_detector_configurations}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export default function ClientLevel() {
  const state = useFinalEvidence()
  return (
    <Panel state={state} title="Client-level GNN attribution" what="the client-level metrics">
      {d => {
        const g = d.gnn
        const o = g.primary.overall
        const auc = d.mechanism.primary.p_malicious_roc_auc
        const sep = d.mechanism.primary.honest_vs_attacker.malicious_probability
        const q6 = d.conclusion.q6_gnn_client_level_discrimination
        return (
          <>
            <div className="final-banner">
              Client-level attribution, measured per client-round. These are <b>not</b> record-level
              FDIA detection metrics and are never combined with them. No other method in this
              experiment produces client-level metrics.
            </div>

            <Card title="Overall, primary configurations" className="final-sub">
              <div className="grid g4">
                {['accuracy', 'precision', 'recall', 'f1'].map(k => (
                  <div key={k}>
                    <div className="lbl">{k}</div>
                    <div className="kpi"><Val value={o[k]?.mean} digits={4} /></div>
                    <div className="note">
                      sd <Val value={o[k]?.std} digits={4} /> · n {o[k]?.n}
                      {o[k]?.undefined ? ` · ${o[k].undefined} undefined` : ''}
                    </div>
                  </div>
                ))}
              </div>
              <p className="note">
                F1 read as 0 where the detector flagged no client at all:{' '}
                <Val value={o.f1_with_zero_for_silent_detector?.mean} digits={4} />. Both readings
                are shown; neither is chosen for the other.
              </p>
              <p className="note">
                Silent-detector configurations: <b>{o.silent_detector_configurations}</b>{' '}
                ({o.silent_detector_pct?.toFixed(1)}%) — the detector flagged nobody, so precision
                is 0/0 and F1 with it. Those cases are counted, not replaced by a zero.
              </p>
            </Card>

            <Card title="Threshold-free separation" className="final-sub">
              <div className="grid g4">
                <div><div className="lbl">ROC AUC of P(malicious)</div>
                  <div className="kpi"><Val value={auc.auc} digits={4} /></div>
                  <div className="note">chance {auc.chance}</div></div>
                <div><div className="lbl">Attacker client-rounds</div>
                  <div className="kpi">{auc.attacker_client_rounds.toLocaleString()}</div></div>
                <div><div className="lbl">Honest client-rounds</div>
                  <div className="kpi">{auc.honest_client_rounds.toLocaleString()}</div></div>
                <div><div className="lbl">Cohen&rsquo;s d on P</div>
                  <div className="kpi"><Val value={sep.cohens_d} digits={3} /></div>
                  <div className="note">honest <Val value={sep.honest_mean} digits={4} /> vs
                    attacker <Val value={sep.attacker_mean} digits={4} /></div></div>
              </div>
              <p className="note">
                The score ranks attackers above honest clients well above chance, independently of
                the decision threshold the detector uses.
              </p>
            </Card>

            <Card title="Limitations" className="final-caution">
              <p className="final-claim">
                The client-level detector provides {d.claim_boundaries.gnn}.
              </p>
              <ul className="note">
                <li>Coordinated scenarios: client-level F1 falls to roughly a seventh of its
                  single-attacker value — see the scenario table below.</li>
                <li>Larger client counts: performance declines from K = 5 to K = 20.</li>
                <li>Uneven operating point: mean client-level accuracy{' '}
                  <Val value={q6.mean_accuracy} digits={4} /> against a flag-nobody baseline of{' '}
                  <Val value={q6.flag_nobody_baseline_accuracy} digits={4} />, exceeded in only{' '}
                  {q6.configurations_beating_the_flag_nobody_baseline_pct.toFixed(1)}% of
                  configurations.</li>
                <li>Silent in {q6.silent_detector_configurations} primary configurations.</li>
              </ul>
            </Card>

            <Card title="By scenario" className="final-sub">
              <GnnTable groups={g.primary.by_scenario} label="Scenario" />
            </Card>
            <Card title="By attacker fraction" className="final-sub">
              <GnnTable groups={g.primary.by_attacker_fraction} label="Fraction" />
            </Card>
            <Card title="By client count" className="final-sub">
              <GnnTable groups={g.primary.by_client_count} label="K" />
            </Card>
            <Card title="By partition" className="final-sub">
              <GnnTable groups={g.primary.by_partition} label="Partition" />
            </Card>

            <Card title="Attacker share and client-level F1" className="final-sub">
              <p className="note">
                Spearman ρ = <Val value={g.attacker_share_vs_f1.spearman_rho} digits={3} />,
                p = {g.attacker_share_vs_f1.p.toExponential(2)}, n = {g.attacker_share_vs_f1.n}.
                {' '}{g.attacker_share_vs_f1.convention}.
              </p>
              <p className="note">{g.attacker_share_vs_f1.caveat}.</p>
            </Card>

            <Card title="Client-level confusion counts" className="final-sub">
              <p className="note">
                Counts are stored per configuration and are never averaged across configurations. The
                mechanism page loads one frozen configuration at a time and shows that
                configuration&rsquo;s own client-level matrix.
              </p>
            </Card>

            <EvidenceSource data={d} parts={['gnn', 'mechanism', 'conclusion']} />
          </>
        )
      }}
    </Panel>
  )
}
