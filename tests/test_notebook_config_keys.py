
"""Daily notebooks must not leak API keys in their configuration dump.

Guards the fix for the ``print('Configuration:', CFG)`` cells in the daily
copper notebooks, which printed the whole configuration dict — API keys
included — into saved notebook output.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DAILY_NOTEBOOKS = ["copper_forecast.ipynb", "copper_forecast_1d.ipynb"]
SENTINELS = {
    "FRED_API_KEY": "SENTINEL_FRED_KEY_123",
    "NASDAQ_DATA_LINK_API_KEY": "SENTINEL_NASDAQ_KEY_456",
    "ALPHA_VANTAGE_API_KEY": "SENTINEL_AV_KEY_789",
    "EIA_API_KEY": "SENTINEL_EIA_KEY_012",
}


def _config_cell_source(notebook: str) -> str:
    cells = json.loads((ROOT / notebook).read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if "print('Configuration:'" in source or 'print("Configuration:"' in source:
            return source
    raise AssertionError(f"no configuration cell found in {notebook}")


def _install_config_module():
    """Load src/config.py without triggering the heavy src package __init__."""
    spec = importlib.util.spec_from_file_location(
        "src.config", ROOT / "src" / "config.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["src.config"] = module
    spec.loader.exec_module(module)
    # stub the src package so 'from src.config import ...' resolves
    if "src" not in sys.modules:
        stub = types.ModuleType("src")
        stub.__path__ = [str(ROOT / "src")]
        sys.modules["src"] = stub


@pytest.mark.parametrize("notebook", DAILY_NOTEBOOKS)
def test_daily_notebook_config_dump_does_not_print_api_keys(notebook, monkeypatch):
    for env, value in SENTINELS.items():
        monkeypatch.setenv(env, value)

    _install_config_module()

    source = _config_cell_source(notebook)
    namespace: dict = {"__name__": "__main__", "os": os}
    buf = io.StringIO()
    with redirect_stdout(buf):
        exec(compile(source, notebook, "exec"), namespace)

    printed = buf.getvalue()
    for value in SENTINELS.values():
        assert value not in printed, (
            f"{notebook} printed an API key ({value!r}) in its configuration dump"
        )
