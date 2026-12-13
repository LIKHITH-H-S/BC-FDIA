"""TrustHistory: per-method record of every client in every observed round.

Stored round-major (one entry per round, as logged by the server). `by_client()` gives the per-client view.
Only observed rounds are stored; nothing is filled in for rounds that did not happen.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrustHistory:
    run_id: str
    method: str
    rounds: list[dict] = field(default_factory=list)     # [{"run_id", "method", "round", "clients": [...]}]

    def add(self, r: int, records: list[dict]) -> None:
        if self.rounds and r <= self.rounds[-1]["round"]:
            raise ValueError("rounds must be added in increasing order")
        self.rounds.append({"run_id": self.run_id, "method": self.method, "round": r, "clients": records})

    def by_client(self) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for entry in self.rounds:
            for rec in entry["clients"]:
                out.setdefault(rec["client_id"], []).append({"round": entry["round"], **rec})
        return out

    def values(self, key: str, min_round: int = 1) -> list[float]:
        return [rec[key] for e in self.rounds if e["round"] >= min_round for rec in e["clients"]
                if rec.get(key) is not None]
