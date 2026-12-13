"""Server-side client order used in P5.

The server fixes ONE content-defined order at round 1: clients sorted by the SHA-256 of their round-1 update bytes
(ties, i.e. byte-identical updates, broken by client id). The order is kept for the whole run (coordination
persistence needs a stable node order). Every server-side stage (trust, coordination random-subset baseline and
peeling tie-breaks, GNN message passing, float64 aggregation sums) then runs in an order that does not depend on
client names or on the order in which updates arrive, so renaming or reordering clients cannot change any output.

`server_view(st)` returns (client_ids, deltas[K, P] float64). Without a canonical order (P1-P4 runs) it returns
the id-sorted view those phases always used, so their outputs are unchanged.
"""
from __future__ import annotations

from .model import tensor_sha256


from ..ordering import deltas_of, server_view  # noqa: F401  (re-exported)


class CanonicalOrder:
    def __init__(self):
        self.order: list[str] | None = None

    def on_round_state(self, st) -> None:
        by = {u.client_id: u for u in st.updates}
        if self.order is None:
            self.order = sorted(by, key=lambda c: (tensor_sha256(by[c].delta), c))
        if set(self.order) != set(by):
            raise ValueError("client set changed during the run")
        st.canonical = (list(self.order), deltas_of(by, self.order))

    def write(self, out_dir) -> dict:
        return {}
