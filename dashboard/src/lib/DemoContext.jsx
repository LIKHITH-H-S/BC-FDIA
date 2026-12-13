// Demonstration state: the measurements the examiner entered, the run's progress and its result.
// The examiner supplies measurements only - there is no attacker selection and no ground truth here. Every
// value a page shows is a decision the pipeline made, fetched from the demonstration API.
import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { get, post, useApi } from './api.js'

const TOKEN_KEY = 'fdia.demo.token'
const Ctx = createContext(null)
export const useDemo = () => useContext(Ctx)

export const clientId = i => 'c' + String(i).padStart(2, '0')
export const clientLabel = i => 'C' + (i + 1)
/** 'c02' -> 'C3', so the table matches the form the examiner filled in. */
export const idToLabel = id => {
  const n = Number(String(id).replace(/^c/, ''))
  return Number.isFinite(n) ? 'C' + (n + 1) : id
}

export function DemoProvider({ children }) {
  const config = useApi('/api/demo/config')
  const [numClients, setNumClients] = useState(null)
  const [rounds, setRounds] = useState(null)
  const [measurements, setMeasurements] = useState({})
  // The token survives a page reload, so a reload mid-demonstration recovers the run instead of losing it.
  // The run itself still lives only in the API process; if it has been evicted, the token is simply dropped.
  const [token, setToken] = useState(() => {
    try { return sessionStorage.getItem(TOKEN_KEY) } catch { return null }
  })
  const [progress, setProgress] = useState(null)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const timer = useRef(null)

  // Defaults come from the project configuration, never from a literal in this file.
  useEffect(() => {
    if (!config.data) return
    setNumClients(n => (n == null ? config.data.default_num_clients : n))
    setRounds(r => (r == null ? config.data.default_rounds : r))
  }, [config.data])

  const stop = useCallback(() => {
    if (timer.current) { clearInterval(timer.current); timer.current = null }
  }, [])

  useEffect(() => {
    try {
      if (token) sessionStorage.setItem(TOKEN_KEY, token)
      else sessionStorage.removeItem(TOKEN_KEY)
    } catch { /* storage unavailable: the demonstration still works, it just will not survive a reload */ }
  }, [token])

  // While a run is in flight, poll its status so the training page can show round i of n. On a reload with a
  // stored token this is also what recovers a finished run.
  useEffect(() => {
    if (!token) return undefined
    let live = true
    const tick = async () => {
      try {
        const p = await get(`/api/demo/runs/${token}/status`)
        if (!live) return
        setProgress(p)
        if (p.status === 'done') {
          stop()
          setResult(await get(`/api/demo/runs/${token}`))
        } else if (p.status === 'failed') {
          stop()
          setError(new Error(p.error || 'the demonstration run failed'))
        }
      } catch (e) {
        if (!live) return
        stop()
        // A token for a run this process no longer has: forget it rather than showing an error.
        if (e.status === 404) { setToken(null); setProgress(null) } else setError(e)
      }
    }
    tick()
    timer.current = setInterval(tick, 1000)
    return () => { live = false; stop() }
  }, [token, stop])

  const start = useCallback(async () => {
    setError(null); setResult(null); setProgress(null); setToken(null)
    try {
      const body = { num_clients: numClients, rounds, seed: config.data.live_seed_range[0], measurements }
      const started = await post('/api/demo/run', body)
      setProgress(started)
      setToken(started.token)
      return started
    } catch (e) {
      setError(e)
      return null
    }
  }, [numClients, rounds, measurements, config.data])

  const reset = useCallback(() => {
    stop(); setToken(null); setProgress(null); setResult(null); setError(null)
    try { sessionStorage.removeItem(TOKEN_KEY) } catch { /* ignore */ }
  }, [stop])

  const setMeasurement = useCallback((cid, feature, value) => {
    setMeasurements(m => {
      const next = { ...m, [cid]: { ...(m[cid] || {}) } }
      if (value === '' || value === null || value === undefined) delete next[cid][feature]
      else next[cid][feature] = Number(value)
      if (!Object.keys(next[cid]).length) delete next[cid]
      return next
    })
  }, [])

  const value = useMemo(() => ({
    config, numClients, setNumClients, rounds, setRounds,
    measurements, setMeasurement, setMeasurements,
    token, progress, result, error, start, reset,
    running: !!token && progress?.status !== 'done' && progress?.status !== 'failed',
    ids: Array.from({ length: numClients || 0 }, (_, i) => clientId(i)),
  }), [config, numClients, rounds, measurements, setMeasurement,
       token, progress, result, error, start, reset])

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}

/** Gate a demo page on there being a finished run, with a clear way forward when there isn't. */
export function NeedsRun({ children, what = 'this page' }) {
  const d = useDemo()
  if (d.error) return <div className="err">Demonstration run failed: {String(d.error.message)}</div>
  if (d.running) {
    return (
      <div className="card">
        <div className="hd"><b>Run in progress</b></div>
        <Progress progress={d.progress} />
        <p className="note">{what} fills in as soon as the run finishes.</p>
      </div>
    )
  }
  if (!d.result) {
    return (
      <div className="card">
        <div className="hd"><b>No demonstration run yet</b></div>
        <p className="note">
          Enter the participating clients and their measurements on <b>Client input</b>, then start the run.
          {what} then shows what the system decided.
        </p>
      </div>
    )
  }
  return children
}

/** Round progress bar. Width is a percentage computed from the API's own round counter. */
export function Progress({ progress }) {
  if (!progress) return null
  const { round = 0, rounds = 0, status } = progress
  const pct = rounds ? Math.round((round / rounds) * 100) : 0
  return (
    <div>
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <span>Round {round} / {rounds}</span>
        <span className="note">{status}{progress.elapsed_s != null ? ` · ${progress.elapsed_s}s` : ''}</span>
      </div>
      <div className="bar"><div className="fill" style={{ width: pct + '%' }} /></div>
    </div>
  )
}
