# Viva bundle — how to run this on Windows

This file was written for this bundle only. It is **not** part of the project, and no project file was
changed to produce it. The project's own `README.md` is included unchanged, but note two things about it:
its "Run it" section predates the final dashboard and does not mention `final.html`, and its opening
summary still describes the **superseded** P5/M8 architecture. Use this file for startup, and `final.html`
for results.

## What is in this bundle

Everything needed to run the **final research dashboard** and the **live demonstration**, and nothing else.
The 1.1 GB superseded `results/p5` tree and the other historical artifacts (`p1`–`p4`, `p6`, `p8`, `p14`)
are deliberately absent. The superseded historical pages are no longer linked anywhere in the UI; if
reached by typing their address (`eval.html`, `main.html#/stored/*`) they will report that
their data is unavailable. That is expected: they are not the research result.

## One-time setup

Open PowerShell in the folder that contains `pyproject.toml`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-api.txt

cd dashboard
npm install
npm run build
cd ..
```

Needs Python 3.10+ and Node 18+. CPU only; no GPU is used anywhere.

If `Activate.ps1` is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
If `torch-geometric` fails to install, run `pip install torch` first, then repeat the install line.

## Every time you want to run it

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/run_api.py --serve-dashboards
```

One terminal. `PYTHONPATH` is not needed — `scripts/run_api.py` adds `src` to the path itself.

## Where to look

| URL | What |
|---|---|
| http://127.0.0.1:8000/ | Launcher |
| **http://127.0.0.1:8000/final.html** | **Research evaluation — the research result** |
| http://127.0.0.1:8000/main.html | Live demonstration flow (and the historical stored-run views) |
| http://127.0.0.1:8000/docs | API documentation |

## Live demonstration limits

Read from `/api/demo/config`, so these are the real constraints, not guesses:

* **Clients: 5, 10 or 20 only.** K = 15 is not offered, because the demonstration selects stored
  calibrations and only those three exist. The research matrix does include K = 15; the difference is
  expected.
* Rounds: default 30, maximum 30. Seeds: 900–999 only (a reserved live range).
* A demonstration run is held in memory, carries `stored_as_research_result: false`, and is never written
  under `results/`.

## Self-check

```powershell
python -m pytest tests/test_p18_final_dashboard.py -q
```

43 tests, all of which pass inside this bundle. They check that the final surface reads only the two final
routes, that its metrics agree with their own stored confusion counts, that the 36 attacker-majority
configurations stay out of the primary figures, and that the scenario definitions come from the frozen
presets.

**Do not run** `scripts/verify_frozen.py` or `scripts/audit_p8.py` here. They check the full 18,945-file
frozen manifest, which needs the complete `results/` tree; in this bundle they will report missing files.
That is the bundle being a subset, not the project being broken.

## If the final dashboard reports a missing payload

```powershell
python scripts/aggregate_p17_dashboard.py
```

`results/p17/analysis/` and the two small matrix files it reads are included so this works offline. It
reads the frozen artifacts and rewrites only `results/p17/dashboard/final_evidence.json`.

## One caveat about git

The bundled `.gitignore` excludes `results/`. If you `git init` here and commit, the artifacts the
dashboards read would not be tracked. Either keep this folder outside git, or adjust that line knowing
what it does.
