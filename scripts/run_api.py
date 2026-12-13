"""Start the read-only dashboards API (P7).

    PYTHONPATH=src python scripts/run_api.py [--host 127.0.0.1] [--port 8000]

Serves only the generated artifacts under results/. There is no write endpoint; /api/whatif recomputes
hypothetical aggregation weights on request and persists nothing.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--serve-dashboards", action="store_true",
                    help="also serve dashboard/dist (run `npm run build` first) from the same origin")
    a = ap.parse_args()
    import uvicorn
    from fdia.api.app import create_app
    uvicorn.run(create_app(ROOT, serve_dashboards=a.serve_dashboards), host=a.host, port=a.port,
                log_level="info")
