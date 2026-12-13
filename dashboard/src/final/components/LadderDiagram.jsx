// The two-step ablation ladder the frozen experiment actually contains.
//
// Two rungs, no more. The second rung is labelled with all four components that move together in it, on the
// rung itself and not in a tooltip, because presenting that step as a single-component effect would be the
// one misreading this page exists to prevent.
import React from 'react'

export default function LadderDiagram({ steps, bundleLabel }) {
  if (!steps) return null
  const step1 = steps.step_1_voltage_trust
  const step2 = steps.step_2_detection_subsystem
  const total = steps.decomposition_of_the_total
  const d = v => (v == null ? 'n/a' : (v > 0 ? '+' : '') + v.toFixed(4))
  const ciText = cell => (cell?.ci95
    ? `95% CI [${cell.ci95[0] > 0 ? '+' : ''}${cell.ci95[0].toFixed(4)}, `
      + `${cell.ci95[1] > 0 ? '+' : ''}${cell.ci95[1].toFixed(4)}]`
    : null)

  const rung = (name, step, extra) => (
    <div className="final-rung">
      <div className="final-rung-arrow">↓</div>
      <div className="final-rung-body">
        <div className="final-rung-name">+ {name}</div>
        {extra && <div className="note final-rung-components">{extra}</div>}
        <div className="final-rung-delta">
          ΔF1 {d(step?.result?.mean_difference)}
          {step?.cell_level && <span className="note"> · {ciText(step.cell_level)}</span>}
        </div>
        {step?.confound && <div className="note">{step.confound}</div>}
      </div>
    </div>
  )

  return (
    <div className="final-ladder">
      <div className="final-step">Standard FedAvg</div>
      {rung('Voltage Trust', step1)}
      <div className="final-step">FedAvg + Trust</div>
      {rung('Detection Bundle', step2, bundleLabel)}
      <div className="final-step final-step-end">Full Proposed</div>
      {total && (
        <div className="final-total">
          <div className="lbl">Total, Proposed − Standard FedAvg</div>
          <div className="kpi">ΔF1 {d(total.proposed_minus_fedavg_f1)}</div>
          <div className="note">
            {d(total.attributable_to_step_1_voltage_trust)} from the trust step
            {' '}({total.share_step_1_pct?.toFixed(1)}%) and
            {' '}{d(total.attributable_to_step_2_detection_bundle)} from the detection bundle
            {' '}({total.share_step_2_pct?.toFixed(1)}%).
          </div>
          <div className="note">{total.note}</div>
        </div>
      )}
    </div>
  )
}
