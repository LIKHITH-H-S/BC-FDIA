// Page 4 — robustness across the dimensions the frozen matrix sweeps.
//
// The attacker-fraction result is the strongest evidence here, and it is stated as stability across the
// evaluated 20-40% sweep rather than as universal robustness. The scenario table shows the losses as
// plainly as the wins; the client-count table shows the non-monotonicity rather than smoothing it.
//
// The attacker-majority configurations are reported at the end of this page, under their own heading and
// after every primary figure, because they measure something different from the rest of the matrix. They
// are excluded from every figure above and from the primary aggregates, and they remain in the record in
// full.
import React from 'react'
import { Card, LineChart, Panel, Val } from '../../lib/ui.jsx'
import { useFinalEvidence, unavailableFor } from '../lib/source.js'
import MethodTable, { BreakdownTable } from '../components/MethodTable.jsx'
import Unavailable from '../components/Unavailable.jsx'
import EvidenceSource from './EvidenceSource.jsx'

const ORDER = ['centralized', 'fedavg', 'fedavg_trust', 'proposed']

export default function Robustness() {
  const state = useFinalEvidence()
  return (
    <Panel state={state} title="Robustness analysis" what="the robustness breakdowns">
      {d => {
        const byFraction = d.scenario.by_fraction_pooled_over_swept_scenarios
        const fractions = Object.keys(byFraction)
        const series = ORDER.map(m => ({
          name: d.methods[m].label,
          points: fractions.map((f, i) => ({ x: i, y: byFraction[f].methods[m].f1.mean })),
        }))
        return (
          <>
            <Card title="Attacker fraction" className="final-sub">
              <p className="note">
                Pooled over the three swept scenarios at {fractions.join(', ')} attacker fraction.
              </p>
              <LineChart series={series} xLabel={`attacker fraction (${fractions.join(' · ')})`}
                yLabel="mean F1" />
              <BreakdownTable data={d} groups={byFraction} label="Fraction" />
              <p className="final-claim">
                Proposed mean F1 remains approximately stable across the 20–40% attacker-fraction
                sweep while the federated baselines decline.
              </p>
              <p className="note">{d.claim_boundaries.attacker_fraction}.</p>
              <Unavailable entry={unavailableFor(d, '10%')} />
            </Card>

            <Card title="Number of clients" className="final-sub">
              <BreakdownTable data={d} groups={d.client_count.by_client_count} label="K" />
              <p className="note">
                Behaviour across K is not monotone, and every method degrades at K = 20. The
                advantage over both federated baselines holds at each client count; the centralized
                model is ahead at K = 20. K = 5 carries fewer primary configurations than the other
                counts because two pinned scenarios are attacker-majority there and are held in the
                stress set.
              </p>
            </Card>

            <Card title="Partition" className="final-sub">
              <BreakdownTable data={d} groups={d.partition.by_partition} label="Partition" />
              <p className="note">
                Paired within each (scenario, fraction, K, seed) so the same configuration is
                compared under both partitions.
              </p>
              <table>
                <thead>
                  <tr><th>Method</th><th>pairs</th><th>mean ΔF1 non-IID − IID</th>
                    <th>median ΔF1</th><th>degraded</th></tr>
                </thead>
                <tbody>
                  {ORDER.map(m => {
                    const p = d.partition.paired_within_configuration_f1[m]
                    return (
                      <tr key={m} className={m === 'proposed' ? 'final-proposed' : ''}>
                        <td>{d.methods[m].label}</td>
                        <td className="note">{p.pairs}</td>
                        <td><Val value={p.mean_f1_change} digits={4} /></td>
                        <td><Val value={p.median_f1_change} digits={4} /></td>
                        <td>{p.degraded_pct.toFixed(1)}%</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
              <p className="note">
                On this evidence the proposed method is the least partition-sensitive of the
                federated methods. That is not the same as improving under non-IID.
              </p>
            </Card>

            <Card title="The six attack scenarios" className="final-sub">
              <p className="note">
                Each definition below is the scenario&rsquo;s own canonical definition as the
                experiment loaded it, not a description written for this page.
              </p>
              <table>
                <thead>
                  <tr><th>Scenario</th><th>Definition</th><th>Attackers</th><th>Attack</th></tr>
                </thead>
                <tbody>
                  {Object.values(d.scenario_definitions ?? {}).map(s => {
                    const a = s.attack
                    const who = a.num_attackers != null
                      ? `${a.num_attackers} (pinned)`
                      : a.attacker_fraction
                        ? `fraction ${a.attacker_fraction}`
                        : '—'
                    const how = [
                      `type ${a.type}`,
                      a.base_primitive ? `primitive ${a.base_primitive}` : null,
                      a.coordinated
                        ? `group ${a.coordinated.group_size}, jitter ${a.coordinated.jitter}`
                        : null,
                      a.on_off
                        ? `on ${a.on_off.p_on} / off ${a.on_off.p_off}, phase ${a.on_off.phase}`
                        : null,
                      a.stealthy ? `eta ${a.stealthy.eta}` : null,
                    ].filter(Boolean).join(' · ')
                    return (
                      <tr key={s.scenario}>
                        <td className="mono">{s.scenario}</td>
                        <td>{s.description}</td>
                        <td className="note">{who}</td>
                        <td className="note">{how}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
              <p className="note">
                The attacker column shows what each scenario&rsquo;s own definition specifies. For
                the scenarios the matrix sweeps —{' '}
                {Object.keys(d.design.scenario_mapping.fraction_swept).join(', ')} — the fraction
                actually run comes from the sweep above
                ({Object.values(d.design.scenario_mapping.fraction_swept)[0].join(', ')}), not from
                the preset&rsquo;s own default; the pinned scenarios take the count shown.
              </p>
              <p className="note">
                Source: {Object.values(d.scenario_definitions ?? {})
                  .map(s => s.source).join(', ')}.
              </p>
            </Card>

            <Card title="Scenario" className="final-sub">
              <BreakdownTable data={d} groups={d.scenario.by_scenario} label="Scenario" />
              <p className="note">
                Where the proposed method loses to a baseline, the table shows it. On these
                configurations it exceeds both federated baselines in two of the six scenarios.
              </p>
              <BreakdownTable data={d} groups={d.scenario.by_scenario_and_fraction}
                label="Scenario @ fraction" />
              <p className="note">
                Pinned scenarios take their attacker count from their own definition, so a fraction
                does not apply to them:{' '}
                {Object.entries(d.scenario.pinned_scenarios)
                  .map(([s, why]) => `${s} — ${why}`).join('; ')}.
              </p>
              <Unavailable entry={unavailableFor(d, 'clean')} />
            </Card>

            <Card title="Not swept by this experiment" className="final-caution">
              <Unavailable entry={unavailableFor(d, 'shifted')} />
            </Card>

            <div className="final-banner" style={{ marginTop: '1.4rem' }}>
              <b>{d.stress.label}.</b> {d.stress.definition}. Excluded from{' '}
              {d.stress.excluded_from} — including every figure above on this page. These
              {' '}{d.stress.configurations} configurations remain in the record in full and are
              reported here, separately, because a defence evaluated against a majority of attackers
              is measuring something different from the rest of the matrix.
            </div>

            <Card title="Attacker-majority composition" className="final-sub">
              <table>
                <thead><tr><th>Scenario and client count</th><th>Attackers / K</th></tr></thead>
                <tbody>
                  {Object.entries(d.stress.composition).map(([k, v]) => (
                    <tr key={k}><td>{k}</td><td className="mono">{v}</td></tr>
                  ))}
                </tbody>
              </table>
            </Card>

            <Card title="Attacker majority — record level, all four methods" className="final-sub">
              <MethodTable data={d} stats={d.stress.record_level} spread />
              <p className="note">
                Record-level FDIA detection is affected far less by an attacker majority than
                client-level attribution is. What degrades in these configurations is which client is
                held responsible, not whether an attacked record is caught.
              </p>
              <BreakdownTable data={d} groups={d.stress.record_level_by_attacker_share}
                label="Attackers / K" />
            </Card>

            <Card title="Attacker majority — client-level attribution" className="final-sub">
              <table>
                <thead>
                  <tr><th>Attackers / K</th><th>n</th><th>Accuracy</th><th>Recall</th>
                    <th>F1 (defined)</th><th>F1 (0 if silent)</th><th>Silent</th></tr>
                </thead>
                <tbody>
                  {Object.entries(d.stress.gnn_by_attacker_share).map(([k, v]) => (
                    <tr key={k}>
                      <td className="mono">{k}</td>
                      <td className="note">{v.configurations}</td>
                      <td><Val value={v.accuracy?.mean} digits={4} /></td>
                      <td><Val value={v.recall?.mean} digits={4} /></td>
                      <td><Val value={v.f1?.mean} digits={4} /></td>
                      <td><Val value={v.f1_with_zero_for_silent_detector?.mean} digits={4} /></td>
                      <td className="note">{v.silent_detector_configurations}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="note">
                Where the scenario fixes the attacker share, every row above has the same share, yet
                the client-level result differs widely between them. On this evidence the effect
                tracks the client count rather than the attacker share: across all{' '}
                {d.gnn.attacker_share_vs_f1.n} configurations the rank correlation between attacker
                share and client-level F1 is{' '}
                <Val value={d.gnn.attacker_share_vs_f1.spearman_rho} digits={3} /> at
                p = {d.gnn.attacker_share_vs_f1.p.toExponential(2)}. A systematic collapse with
                attacker share is therefore not supported.
              </p>
              <p className="note">
                Complete collapse to F1 of zero occurs in{' '}
                {d.gnn.degenerate_stress_analysis.complete_collapse_f1_zero.configurations} of{' '}
                {d.gnn.degenerate_stress_analysis.complete_collapse_f1_zero.of} configurations.
              </p>
            </Card>

            <Card title="Attacker majority — pooled counts" className="final-sub">
              <p className="note">A sum over these configurations, not an average of matrices.</p>
              <table>
                <thead><tr><th>Method</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th>
                  <th>micro F1</th></tr></thead>
                <tbody>
                  {ORDER.map(m => {
                    const p = d.stress.pooled_counts[m]
                    const c = p.pooled_confusion_counts
                    return (
                      <tr key={m} className={m === 'proposed' ? 'final-proposed' : ''}>
                        <td>{d.methods[m].label}</td>
                        <td>{c.tp}</td><td>{c.fp}</td><td>{c.fn}</td><td>{c.tn}</td>
                        <td><Val value={p.micro_f1} digits={4} /></td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </Card>

            <EvidenceSource data={d}
              parts={['scenario', 'client_count', 'partition', 'stress', 'gnn']} />
          </>
        )
      }}
    </Panel>
  )
}
