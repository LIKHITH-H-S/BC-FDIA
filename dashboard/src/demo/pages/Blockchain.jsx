// Blockchain: the latest blocks of this demonstration run's ledger and its verification. The chain is built
// and checked by the project's ledger implementation; this page computes nothing itself.
import React from 'react'
import { Panel, Table, Tag } from '../../lib/ui.jsx'
import { useApi } from '../../lib/api.js'
import { NeedsRun, useDemo } from '../../lib/DemoContext.jsx'

const short = (v, n = 16) => (v == null ? '—' : String(v).slice(0, n))

/** Ledger integrity, at ledger level: the chain either verifies end to end or it does not.
 *
 *  This is the only status the frozen ledger record supports. There is no per-block status field in a
 *  block (a block carries round, records, hashes, Merkle root, nonce and difficulty), so no per-block
 *  status is displayed. This never reports anything about a client.
 */
function Verdict({ v }) {
  if (!v) return null
  const ok = v.valid ?? (v.verdict === 'VALID')
  return (
    <Tag kind={ok ? 'ok' : 'bad'}>
      {ok ? 'Ledger integrity: VALID' : 'Ledger integrity: TAMPERED — ' + (v.status || []).join(', ')}
    </Tag>
  )
}

export default function Blockchain() {
  const d = useDemo()
  const led = useApi(d.result ? `/api/demo/runs/${d.token}/ledger` : null)
  const blocks = led.data?.blocks || []
  const latest = blocks.slice(-3)

  return (
    <NeedsRun what="Blockchain">
      <Panel state={led} title="Blockchain ledger" what="the ledger">
        {data => (<>
        <div className="row">
          <Verdict v={data.verification} />
          <span className="chip"><b>blocks</b>{blocks.length}</span>
          <span className="chip"><b>difficulty</b>{data.difficulty}</span>
        </div>
        <p className="note">{data.pow_rule}</p>

        <div className="grid g3" style={{ marginTop: '.8rem' }}>
          {latest.map(b => (
            <div className="card" key={b.index}>
              <div className="hd">
                <b>Block #{b.index}</b>
              </div>
              <Table cols={['Field', 'Value']} rows={[
                ['logical timestamp', b.timestamp_logical],
                ['previous hash', short(b.previous_hash)],
                ['Merkle root', short(b.merkle_root)],
                ['aggregate hash', short(b.aggregate_hash)],
                ['block hash', short(b.block_hash)],
                ['nonce', b.nonce],
              ]} render={r => <><td className="lbl">{r[0]}</td><td className="mono">{String(r[1])}</td></>} />
            </div>
          ))}
        </div>

        <details style={{ marginTop: '.8rem' }}>
          <summary>All {blocks.length} blocks</summary>
          <Table maxHeight="40vh"
                 cols={['#', 'Timestamp', 'Previous hash', 'Merkle root', 'Block hash', 'Nonce']}
                 rows={blocks}
                 render={b => (<>
                   <td>{b.index}</td>
                   <td className="mono">{b.timestamp_logical}</td>
                   <td className="mono">{short(b.previous_hash, 10)}</td>
                   <td className="mono">{short(b.merkle_root, 10)}</td>
                   <td className="mono">{short(b.block_hash, 10)}</td>
                   <td style={{ textAlign: 'right' }}>{b.nonce}</td>
                 </>)} />
        </details>

        <p className="note" style={{ marginTop: '.7rem' }}>
          This is a <b>simulated hash-linked blockchain ledger</b>: append-only blocks bound by hashes, with
          Merkle roots and proof of work. It is not a production or decentralized blockchain — there is no
          peer-to-peer network and no consensus among independent nodes. It gives tamper <i>evidence</i>: an
          alteration is detectable. It records decisions and never influences them.
        </p>
        </>)}
      </Panel>

    </NeedsRun>
  )
}
