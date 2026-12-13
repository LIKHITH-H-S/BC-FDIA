// The final research dashboard's ONLY data adapter.
//
// Every page of this surface obtains its evidence through this module, and this module reads exactly two
// API routes: the frozen P17 experiment's payload and one frozen configuration's stored detail. It reads
// no other path. Nothing from the superseded P5 experiment, the P14 aggregate, the M1-M8 ladder, the
// 12-feature GNN, the old trust engine, the old 0.8 graph rule or the old capped/exclusion aggregation can
// reach a final page, because there is no code path by which it could arrive.
//
// No value is computed here. The adapter fetches, and the pages render what was stored.
import { useApi } from '../../lib/api.js'

/** The single route carrying the frozen experiment's evidence. */
export const FINAL_PATH = '/api/evaluation/final'
/** The single route carrying one frozen configuration's stored detail. */
export const FINAL_RUN_PATH = '/api/evaluation/final/run'

/** The frozen P17 evidence payload. One fetch per session; useApi keys on the path. */
export function useFinalEvidence() {
  return useApi(FINAL_PATH)
}

/**
 * One frozen configuration's stored detail.
 * The id travels as a query parameter, so the request path stays a literal.
 */
export function useConfiguration(experimentId) {
  return useApi(experimentId ? FINAL_RUN_PATH : null,
    experimentId ? { experiment_id: experimentId } : undefined)
}

/** The provenance stanza, or null before the payload has arrived. */
export function provenanceOf(data) {
  return data?.provenance ?? null
}

/** The claim boundary text the payload carries for a given key, so wording and data stay together. */
export function boundary(data, key) {
  return data?.claim_boundaries?.[key] ?? null
}

/** The payload's unavailable-evidence entry whose item text contains `needle`, if any. */
export function unavailableFor(data, needle) {
  const want = String(needle).toLowerCase()
  return (data?.unavailable ?? []).find(u => u.item.toLowerCase().includes(want)) ?? null
}

/** Method keys in presentation order, taken from the payload rather than assumed here. */
export function methodOrder(data) {
  const order = ['centralized', 'fedavg', 'fedavg_trust', 'proposed']
  const present = data?.methods ? Object.keys(data.methods) : []
  return order.filter(m => present.includes(m))
}
