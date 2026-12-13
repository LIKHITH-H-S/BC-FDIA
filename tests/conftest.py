from pathlib import Path

import pytest

from fdia.config import load_config
from fdia.pipeline.p0 import prepare

ROOT = Path(__file__).resolve().parents[1]


def cfg_for(scenario=None, **overrides):
    overlays = [ROOT / "config/scenarios" / f"{scenario}.yaml"] if scenario else []
    ov = {"run.scenario": scenario} if scenario else {}
    ov.update(overrides)
    return load_config(ROOT / "config/default.yaml", overlays, ov)


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def prepared():
    return prepare(cfg_for(), ROOT, write=False)
