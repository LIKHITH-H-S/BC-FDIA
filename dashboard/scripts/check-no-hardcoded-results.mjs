#!/usr/bin/env node
/**
 * Static check: no experimental result may be written into the dashboard source.
 *
 * Every metric the dashboards display must come from the read-only API. This script fails if a source file
 * contains a decimal literal that could be a stored metric, unless it is in a short allow-list of layout
 * constants (chart sizes, opacities, axis ticks) or is clearly a UI value.
 *
 * It also fails on an assignment whose name looks like a metric (f1, auc, asr, fpr, precision, recall, p_thr,
 * kappa, ...) bound to a numeric literal, which is the exact pattern the project forbids:  const f1 = 0.545
 */
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { join, relative } from 'node:path'

const ROOT = new URL('..', import.meta.url).pathname
const SRC = join(ROOT, 'src')
// Layout and axis constants that are allowed to be numeric literals.
const ALLOWED_DECIMALS = new Set(['0.0', '1.0', '0.25', '0.5', '0.75', '0.8', '0.1', '0.2', '0.3', '0.4',
  '0.45', '0.05', '0.6', '0.7', '0.9', '0.35', '0.82', '0.78', '0.72', '0.74', '0.76', '0.95', '0.85',
  '0.667', '2.5', '3.5', '1.5', '1.6', '2.8', '4.5', '1.25', '1.4', '1.1', '1.6rem'])
const DECIMAL = /(?<![\w.])(\d+\.\d+)(?![\w.])/g
const ASSIGN = /(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(-?\d+\.\d+)/g

function files(dir) {
  return readdirSync(dir).flatMap(n => {
    const p = join(dir, n)
    return statSync(p).isDirectory() ? files(p) : (/\.(jsx?|tsx?|css)$/.test(n) ? [p] : [])
  })
}

const problems = []
for (const f of files(SRC)) {
  const rel = relative(ROOT, f)
  const text = readFileSync(f, 'utf8')
  const lines = text.split('\n')
  if (rel.endsWith('.css')) continue                       // styles only
  lines.forEach((line, i) => {
    const code = line.replace(/\/\/.*$/, '').replace(/\/\*[\s\S]*?\*\//g, '')
    if (/^\s*\*/.test(line)) return                        // block comment body
    let m
    const re = new RegExp(ASSIGN.source, 'g')
    while ((m = re.exec(code))) {
      problems.push(`${rel}:${i + 1}  assignment of a numeric literal: ${m[1]} = ${m[2]}`)
    }
    const d = new RegExp(DECIMAL.source, 'g')
    while ((m = d.exec(code))) {
      if (ALLOWED_DECIMALS.has(m[1])) continue
      // a decimal that sits next to a metric-looking word is the dangerous case
      problems.push(`${rel}:${i + 1}  unexpected decimal literal ${m[1]} in: ${code.trim().slice(0, 90)}`)
    }
  })
}

if (problems.length) {
  console.error('Hard-coded-result audit FAILED:')
  problems.forEach(p => console.error('  ' + p))
  process.exit(1)
}
console.log('Hard-coded-result audit passed: no experimental value is written into the dashboard source.')
