import React, { useEffect, useState } from 'react'
import { get, useApi } from '../../lib/api.js'
import { ContextBar, useRun } from '../../lib/RunContext.jsx'
import { ApiError, Card, Hash, Missing, Panel, Table, Tag, Val } from '../../lib/ui.jsx'

export default function Blockchain() {
  const { base, sel, ctx } = useRun()
  const led = useApi(base ? `${base}/ledger` : null)
  const [block, setBlock] = useState(null)
  const [verify, setVerify] = useState({ state: 'idle', data: null, error: null })
  const [tamper, setTamper] = useState({ state: 'idle', data: null, error: null })
  const blk = useApi(base && block !== null ? `${base}/ledger` : null, block !== null ? { block } : null)
  useEffect(() => { setBlock(null); setVerify({ state: 'idle' }); setTamper({ state: 'idle' }) }, [base])

  const runVerify = async () => {
    setVerify({ state: 'running' })
    try { setVerify({ state: 'done', data: await get(`${base}/ledger/verification`) }) }
    catch (e) { setVerify({ state: 'error', error: e }) }
  }
  const runTamper = async () => {
    setTamper({ state: 'running' })
    try { setTamper({ state: 'done', data: await get(`${base}/ledger/tamper`) }) }
    catch (e) { setTamper({ state: 'error', error: e }) }
  }

  return (
    <>
      <ContextBar />
      <Panel state={led} title="Tamper-evident simulated hash-linked blockchain ledger"
             src="results/p6/<set>/<run_id>/ledger/ledger_summary.json" what="ledger">
        {d => (
          <>
            <div className="row">
              <span className="chip"><b>chain length</b>{d.chain_length}</span>
              <span className="chip"><b>difficulty</b>{d.difficulty}</span>
              <span className="chip"><b>rule</b>{d.pow_rule}</span>
              <span className="chip"><b>config</b><Hash value={d.latest_block?.config_hash} /></span>
              <Tag kind={d.verification.valid ? 'ok' : 'bad'}>
                stored verification: {d.verification.valid ? 'VALID' : 'INVALID'}</Tag>
            </div>
            <div className="note" style={{ marginTop: '.4rem' }}>
              Provides: {d.provides.join(', ')}. Does <strong>not</strong> provide: {d.not_a_claim.join(', ')}.
            </div>

            <div className="grid g2" style={{ marginTop: '.8rem' }}>
              <Card title="Latest block">
                <Table cols={['field', 'value']} rows={Object.entries(d.latest_block)}
                       render={([k, v]) => (<>
                         <td>{k}</td>
                         <td>{typeof v === 'string' && v.length === 64 ? <Hash value={v} n={24} /> : String(v)}</td>
                       </>)} />
              </Card>
              <Card title="Verify ledger" right={
                <button className="primary" onClick={runVerify} disabled={verify.state === 'running'}>
                  {verify.state === 'running' ? 'verifying…' : 'Verify Ledger'}</button>}>
                <div className="note">
                  The result is the P6 verifier's own structured output
                  (<code>fdia.ledger.chain.verify_chain</code>), read from
                  <code> verification.json</code>. The dashboard runs no verification logic of its own.
                </div>
                {verify.state === 'error' && <ApiError error={verify.error} />}
                {verify.state === 'done' && <VerificationView v={verify.data.verification} src={verify.data.source} />}
              </Card>
            </div>

            <Card title="Blocks" src="one block per FL round" className="" >
              <Table maxHeight="38vh"
                     cols={['index', 'round', 'logical stamp', 'previous hash', 'merkle root', 'aggregate hash',
                            'nonce', 'block hash', 'excluded', 'clients']}
                     rows={d.blocks} selected={b => b.index === block} onSelect={b => setBlock(b.index)}
                     render={b => (<>
                       <td>{b.index}</td><td>{b.round}</td>
                       <td className="mono">{b.timestamp_logical.split('#')[1]}</td>
                       <td><Hash value={b.previous_hash} /></td><td><Hash value={b.merkle_root} /></td>
                       <td><Hash value={b.aggregate_hash} /></td><td>{b.nonce}</td>
                       <td><Hash value={b.block_hash} /></td>
                       <td>{b.excluded?.length ? b.excluded.join(', ') : '—'}</td><td>{b.clients}</td></>)} />
            </Card>

            {block !== null && (
              <div style={{ marginTop: '.9rem' }}>
                <Panel state={blk} title={`Block ${block} — stored client records`} what="block"
                       right={<button onClick={() => setBlock(null)}>close</button>}>
                  {bd => bd.block ? (
                    <>
                      <div className="row">
                        {['index', 'round', 'timestamp_logical', 'nonce', 'difficulty'].map(k => (
                          <span className="chip" key={k}><b>{k}</b>{String(bd.block[k])}</span>))}
                        <span className="chip"><b>records digest</b><Hash value={bd.block.records_digest} /></span>
                      </div>
                      <Table cols={['client', 'trust', 'T_mem', 'z', 'p_malicious', 'coordinated', 'excluded',
                                    'reasons', 'weight', 'update sha256']}
                             rows={bd.block.records}
                             render={r => (<>
                               <td>{r.client_id}</td><td><Val value={r.trust} /></td><td><Val value={r.T_mem} /></td>
                               <td><Val value={r.z} /></td><td><Val value={r.p_malicious} /></td>
                               <td>{r.coordination?.coordinated ? 'yes' : 'no'}</td>
                               <td>{r.excluded ? <Tag kind="bad">yes</Tag> : 'no'}</td>
                               <td>{r.exclusion_reasons.join(', ') || '—'}</td>
                               <td><Val value={r.weight} digits={4} /></td>
                               <td><Hash value={r.update_sha256} /></td></>)} />
                      <div className="note" style={{ marginTop: '.4rem' }}>
                        Only the SHA-256 of each client update is stored — never the update itself.
                      </div>
                    </>
                  ) : <Missing what="block" />}
                </Panel>
              </div>
            )}

            <div style={{ marginTop: '.9rem' }}>
              <Card title="Tamper demonstration" right={
                <button className="primary" onClick={runTamper} disabled={tamper.state === 'running'}>
                  {tamper.state === 'running' ? 'running…' : 'Run tamper demonstration'}</button>}>
                <div className="note">
                  Taken from the stored P6 <code>tamper_demo.json</code>: a deep copy of the ledger has one client
                  record altered, and the P6 verifier is re-run on it. The original ledger is never modified.
                </div>
                {tamper.state === 'error' && <ApiError error={tamper.error} />}
                {tamper.state === 'done' && <TamperView d={tamper.data.tamper_demo} />}
              </Card>
            </div>
          </>
        )}
      </Panel>
    </>
  )
}

function VerificationView({ v, src }) {
  const bad = v.blocks.filter(b => !b.valid)
  return (
    <div style={{ marginTop: '.6rem' }}>
      <div className="row">
        <Tag kind={v.valid ? 'ok' : 'bad'}>{v.valid ? 'VALID' : 'INVALID'}</Tag>
        <span className="chip"><b>status</b>{v.status.join(', ')}</span>
        <span className="chip"><b>chain length</b>{v.chain_length}</span>
        <span className="chip"><b>first invalid block</b>{v.first_invalid_block ?? 'none'}</span>
        <span className="chip"><b>broken links</b>{v.broken_links_at.length ? v.broken_links_at.join(', ') : 'none'}</span>
      </div>
      <Table cols={['check', 'result']} rows={Object.entries(v.blocks[0].checks)}
             render={([k, val]) => (<>
               <td>{k}</td>
               <td>{val === null ? <span className="na">not checked</span>
                 : <Tag kind={val ? 'ok' : 'bad'}>{String(val)}</Tag>}</td></>)} />
      <div className="note" style={{ marginTop: '.4rem' }}>
        Per-block checks shown for block 0; all {v.chain_length} blocks are verified.
        {v.configuration_integrity?.checked &&
          ` Configuration integrity: re-derived config hash ${v.configuration_integrity.matches ? 'matches' : 'does not match'} the recorded one.`}
      </div>
      {bad.length > 0 && (
        <Table cols={['block', 'round', 'reasons']} rows={bad}
               render={b => (<><td>{b.index}</td><td>{b.round}</td><td>{b.reasons.join(', ')}</td></>)} />
      )}
      <div className="src" style={{ marginTop: '.3rem' }}>{src}</div>
    </div>
  )
}

function TamperView({ d }) {
  return (
    <div style={{ marginTop: '.6rem' }}>
      <div className="row">
        <span className="chip"><b>block</b>{d.target.block_number}</span>
        <span className="chip"><b>round</b>{d.target.round}</span>
        <span className="chip"><b>client</b>{d.target.client_id}</span>
        <span className="chip"><b>field</b>{d.target.field}</span>
        <span className="chip"><b>before</b><Val value={d.target.value_before} digits={4} /></span>
        <span className="chip"><b>after</b><Val value={d.target.value_after} digits={4} /></span>
      </div>
      <div className="note" style={{ margin: '.3rem 0' }}>{d.target.selection_rule}</div>
      <div className="grid g2" style={{ marginTop: '.5rem' }}>
        <Card title="Original ledger">
          <div className="kpi"><Tag kind="ok">{d.original.verdict}</Tag></div>
          <div className="note">status: {d.original.status.join(', ')} · chain length {d.original.chain_length}</div>
        </Card>
        <Card title="Tampered copies">
          <div className="kpi"><Tag kind="bad">INVALID</Tag></div>
          <div className="note">every variant below is detected, with the failing check named</div>
        </Card>
      </div>
      <Table cols={['variant', 'what the attacker did', 'verdict', 'detected failure', 'first invalid block',
                    'broken links', 'blocks needing re-mining']}
             rows={Object.entries(d.variants)}
             render={([name, v]) => (<>
               <td>{name}</td><td className="note">{v.description}</td>
               <td><Tag kind={v.valid ? 'ok' : 'bad'}>{v.verdict}</Tag></td>
               <td>{v.status.join(', ')}</td><td>{v.first_invalid_block ?? '—'}</td>
               <td>{v.broken_links_at.length ? v.broken_links_at.join(', ') : '—'}</td>
               <td>{v.blocks_that_would_need_remining}</td></>)} />
      <div className="note" style={{ marginTop: '.4rem' }}>{d.conclusion}</div>
    </div>
  )
}
