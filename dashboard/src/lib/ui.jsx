// Shared presentation components for both dashboards. Contains layout, formatting and small SVG charts.
// No experimental value is defined in this file: every number it renders is passed in from an API response.
import React from 'react'
import { MISSING, ci, num } from './format.js'

export function Card({ title, src, right, children, className = '' }) {
  return (
    <section className={`card ${className}`}>
      {(title || src || right) && (
        <div className="hd">
          <div>{title && <h3>{title}</h3>}</div>
          <div className="row">{right}{src && <span className="src">{src}</span>}</div>
        </div>
      )}
      {children}
    </section>
  )
}

/** A stored metric. A null/undefined value renders the missing-data message, never a zero. */
export function Metric({ label, value, suffix = '', digits = 3, row, ciKey, hint }) {
  const text = row && ciKey ? ci(row, ciKey, digits) : num(value, digits)
  return (
    <div>
      <div className="lbl">{label}</div>
      {text === null ? <div className="na">{MISSING}</div>
        : <div className="kpi">{text}{suffix}</div>}
      {hint && <div className="note">{hint}</div>}
    </div>
  )
}

export function Val({ value, digits = 3, suffix = '' }) {
  const t = num(value, digits)
  return t === null ? <span className="na" title={MISSING}>n/a</span> : <>{t}{suffix}</>
}

export function Hash({ value, n = 12, label }) {
  if (!value) return <span className="na">n/a</span>
  return <span className="mono" title={value}>{label ? label + ' ' : ''}{value.slice(0, n)}…</span>
}

export function Tag({ kind = 'dim', children, title }) {
  return <span className={`tag ${kind}`} title={title}>{children}</span>
}

export function Loading({ what = 'data' }) {
  return <div className="note">Loading {what}…</div>
}

export function ApiError({ error }) {
  if (!error) return null
  return <div className="err">{error.status === 404 ? MISSING : 'API error'}: {String(error.message)}</div>
}

export function Missing({ what }) {
  return <div className="na">{MISSING}{what ? ` — ${what}` : ''}</div>
}

/** Panel that gates children on a loading/error/empty API state so no page ever invents a value. */
export function Panel({ state, title, src, right, children, what = 'data', className }) {
  return (
    <Card title={title} src={src} right={right} className={className}>
      {state.loading ? <Loading what={what} />
        : state.error ? <ApiError error={state.error} />
          : state.data ? children(state.data) : <Missing what={what} />}
    </Card>
  )
}

export function Table({ cols, rows, render, selected, onSelect, maxHeight }) {
  return (
    <div className="scroll" style={maxHeight ? { maxHeight } : undefined}>
      <table>
        <thead><tr>{cols.map(c => <th key={c.key ?? c}>{c.label ?? c}</th>)}</tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.key ?? i} className={selected && selected(r) ? 'sel' : ''}
                onClick={onSelect ? () => onSelect(r) : undefined}
                style={onSelect ? { cursor: 'pointer' } : undefined}>
              {render(r, i)}
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length === 0 && <Missing />}
    </div>
  )
}

// ----------------------------------------------------------------------------- tiny SVG charts
const PAD = { l: 44, r: 10, t: 10, b: 22 }
const SERIES_COLORS = ['#6aa9ff', '#49c17a', '#e5b94e', '#d2688f', '#9b8cff', '#4fc4c0', '#e46a6a', '#9aa3b2',
  '#c0d860', '#ff9f68']

function scale(domain, range) {
  const [d0, d1] = domain, [r0, r1] = range
  const span = d1 - d0 || 1
  return v => r0 + ((v - d0) / span) * (r1 - r0)
}

function Axes({ w, h, xDomain, yDomain, xTicks, yTicks, xLabel, yLabel }) {
  const x = scale(xDomain, [PAD.l, w - PAD.r])
  const y = scale(yDomain, [h - PAD.b, PAD.t])
  return (
    <g>
      {yTicks.map(t => (
        <g key={'y' + t}>
          <line className="gridline" x1={PAD.l} x2={w - PAD.r} y1={y(t)} y2={y(t)} />
          <text className="tick" x={PAD.l - 5} y={y(t) + 3} textAnchor="end">{t}</text>
        </g>
      ))}
      {xTicks.map(t => (
        <text key={'x' + t} className="tick" x={x(t)} y={h - PAD.b + 12} textAnchor="middle">{t}</text>
      ))}
      <line className="axis" x1={PAD.l} x2={w - PAD.r} y1={h - PAD.b} y2={h - PAD.b} />
      <line className="axis" x1={PAD.l} x2={PAD.l} y1={PAD.t} y2={h - PAD.b} />
      {yLabel && <text className="tick" x={4} y={PAD.t + 4}>{yLabel}</text>}
      {xLabel && <text className="tick" x={w - PAD.r} y={h - 3} textAnchor="end">{xLabel}</text>}
    </g>
  )
}

function ticksOf(d0, d1, n = 5) {
  const out = []
  for (let i = 0; i <= n; i++) out.push(+(d0 + ((d1 - d0) * i) / n).toFixed(3))
  return out
}

/**
 * Multi-series line chart. series = [{ name, color?, points:[{x,y,mark?}] }].
 * Points whose y is null are gaps, never drawn as zero.
 */
export function LineChart({ series, w = 560, h = 220, yDomain, xLabel, yLabel, marks = true, legend = true }) {
  const pts = series.flatMap(s => s.points.filter(p => p.y !== null && p.y !== undefined))
  if (!pts.length) return <Missing what="nothing to plot" />
  const xs = pts.map(p => p.x), ys = pts.map(p => p.y)
  const xd = [Math.min(...xs), Math.max(...xs)]
  const yd = yDomain ?? [Math.min(...ys, 0), Math.max(...ys)]
  const x = scale(xd, [PAD.l, w - PAD.r]), y = scale(yd, [h - PAD.b, PAD.t])
  return (
    <div>
      <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img">
        <Axes w={w} h={h} xDomain={xd} yDomain={yd} xTicks={ticksOf(xd[0], xd[1], Math.min(6, xd[1] - xd[0]))}
              yTicks={ticksOf(yd[0], yd[1], 4)} xLabel={xLabel} yLabel={yLabel} />
        {series.map((s, i) => {
          const color = s.color ?? SERIES_COLORS[i % SERIES_COLORS.length]
          const segs = []
          let cur = []
          s.points.forEach(p => {
            if (p.y === null || p.y === undefined) { if (cur.length) segs.push(cur); cur = [] } else cur.push(p)
          })
          if (cur.length) segs.push(cur)
          return (
            <g key={s.name}>
              {segs.map((seg, j) => (
                <polyline key={j} fill="none" stroke={color} strokeWidth="1.6"
                          points={seg.map(p => `${x(p.x)},${y(p.y)}`).join(' ')} />
              ))}
              {marks && s.points.filter(p => p.mark && p.y !== null).map(p => (
                <circle key={p.x} cx={x(p.x)} cy={y(p.y)} r="2.8" fill="#e46a6a" stroke="#1b1012" />
              ))}
            </g>
          )
        })}
      </svg>
      {legend && (
        <div className="legend">
          {series.map((s, i) => (
            <span key={s.name}><i style={{ background: s.color ?? SERIES_COLORS[i % SERIES_COLORS.length] }} />
              {s.name}</span>
          ))}
          {marks && <span><i style={{ background: '#e46a6a', borderRadius: '50%' }} />excluded round</span>}
        </div>
      )}
    </div>
  )
}

/** Grouped bars. groups = [{ label, values:[{name, value, color?}] }]; null values are skipped. */
export function BarChart({ groups, w = 560, h = 240, yDomain, yLabel, legend = true }) {
  const vals = groups.flatMap(g => g.values.map(v => v.value)).filter(v => v !== null && v !== undefined)
  if (!vals.length) return <Missing what="nothing to plot" />
  const yd = yDomain ?? [Math.min(0, ...vals), Math.max(...vals)]
  const y = scale(yd, [h - PAD.b, PAD.t])
  const bandW = (w - PAD.l - PAD.r) / Math.max(groups.length, 1)
  const names = [...new Set(groups.flatMap(g => g.values.map(v => v.name)))]
  const barW = Math.max(2, (bandW * 0.8) / Math.max(names.length, 1))
  return (
    <div>
      <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img">
        <Axes w={w} h={h} xDomain={[0, 1]} yDomain={yd} xTicks={[]} yTicks={ticksOf(yd[0], yd[1], 4)}
              yLabel={yLabel} />
        {groups.map((g, gi) => (
          <g key={g.label}>
            {g.values.map((v, vi) => {
              if (v.value === null || v.value === undefined) return null
              const color = v.color ?? SERIES_COLORS[names.indexOf(v.name) % SERIES_COLORS.length]
              const cx = PAD.l + gi * bandW + bandW * 0.1 + vi * barW
              const y0 = y(Math.max(0, yd[0])), y1 = y(v.value)
              return <rect key={v.name} x={cx} y={Math.min(y0, y1)} width={barW - 1}
                           height={Math.abs(y1 - y0)} fill={color}>
                <title>{`${g.label} · ${v.name}: ${v.value}`}</title></rect>
            })}
            <text className="tick" x={PAD.l + gi * bandW + bandW / 2} y={h - PAD.b + 12}
                  textAnchor="middle">{g.label}</text>
          </g>
        ))}
      </svg>
      {legend && names.length > 1 && (
        <div className="legend">
          {names.map((n, i) => <span key={n}><i style={{ background: SERIES_COLORS[i % SERIES_COLORS.length] }} />{n}</span>)}
        </div>
      )}
    </div>
  )
}

/** Scatter plot, used for the GNN operating points (FPR vs recall). */
export function Scatter({ points, w = 420, h = 300, xLabel, yLabel, diagonal = true }) {
  const ok = points.filter(p => p.x !== null && p.y !== null && p.x !== undefined && p.y !== undefined)
  if (!ok.length) return <Missing what="nothing to plot" />
  const x = scale([0, 1], [PAD.l, w - PAD.r]), y = scale([0, 1], [h - PAD.b, PAD.t])
  return (
    <div>
      <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img">
        <Axes w={w} h={h} xDomain={[0, 1]} yDomain={[0, 1]} xTicks={[0, 0.25, 0.5, 0.75, 1]}
              yTicks={[0, 0.25, 0.5, 0.75, 1]} xLabel={xLabel} yLabel={yLabel} />
        {diagonal && <line className="gridline" x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} strokeDasharray="3 3" />}
        {ok.map((p, i) => (
          <g key={p.label ?? i}>
            <circle cx={x(p.x)} cy={y(p.y)} r="4.5"
                    fill={p.color ?? SERIES_COLORS[i % SERIES_COLORS.length]}>
              <title>{`${p.label}: x=${p.x}, y=${p.y}`}</title>
            </circle>
            {p.label && <text className="tick" x={x(p.x) + 7} y={y(p.y) + 3}>{p.label}</text>}
          </g>
        ))}
      </svg>
    </div>
  )
}

/** Confusion matrix from a stored {tp,fp,fn,tn} object. */
export function Confusion({ c, labels = ['malicious', 'honest'] }) {
  if (!c) return <Missing what="confusion matrix" />
  const cell = (v, kind) => <td><span className={`tag ${kind}`}>{v}</span></td>
  return (
    <table>
      <thead><tr><th /><th>predicted {labels[0]}</th><th>predicted {labels[1]}</th></tr></thead>
      <tbody>
        <tr><td>actual {labels[0]}</td>{cell(c.tp, 'ok')}{cell(c.fn, 'bad')}</tr>
        <tr><td>actual {labels[1]}</td>{cell(c.fp, 'bad')}{cell(c.tn, 'ok')}</tr>
      </tbody>
    </table>
  )
}

/** The fixed pipeline order, drawn as a one-way flow. The ledger is an audit sink, never a feedback path. */
export function Flow({ stages, active }) {
  return (
    <div className="flow">
      {stages.map((s, i) => (
        <React.Fragment key={s.name}>
          {i > 0 && <div className="arrow">→</div>}
          <div className={`step ${s.applies === false ? 'off' : ''} ${active === s.name ? 'sel' : ''}`}>
            <div className="n">{s.stage ?? i + 1}</div>
            <div>{s.name}</div>
            {s.hint && <div className="note">{s.hint}</div>}
          </div>
        </React.Fragment>
      ))}
    </div>
  )
}

export function GroundTruthBox({ children, title = 'Ground truth — evaluation only' }) {
  return (
    <div className="gtbox">
      <div className="hd">{title}</div>
      <div className="note" style={{ marginBottom: '.4rem' }}>
        Never an input to trust, coordination, the GNN, the decision or aggregation. Shown here only to let an
        auditor compare detector output against the labels after the run.
      </div>
      {children}
    </div>
  )
}

export function Select({ label, value, onChange, options, allLabel }) {
  return (
    <label className="row" style={{ gap: '.3rem' }}>
      <span className="lbl">{label}</span>
      <select value={value ?? ''} onChange={e => onChange(e.target.value === '' ? null : e.target.value)}>
        {allLabel && <option value="">{allLabel}</option>}
        {options.map(o => (
          <option key={String(o.value ?? o)} value={String(o.value ?? o)}>{o.label ?? String(o.value ?? o)}</option>
        ))}
      </select>
    </label>
  )
}
