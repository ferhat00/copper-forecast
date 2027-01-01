"""The Kaggle notebooks must not publish the private settings file.

Kaggle publishes everything a notebook leaves in /kaggle/working as its output.
Guards the fix for the notebooks that copied the settings file, API keys
included, from a private dataset into that folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = {"eia": {"api_key": "k3yEIAk3yEIA"}, "data": {"start_date": "1990-01-01"}}


@pytest.mark.parametrize(
    "notebook, dataset_file",
    [
        ("copper_forecast_kaggle.ipynb", "2026-06-23-copper-monthly/config_monthly.yaml"),
        ("copper_forecast_kaggle_monthly.ipynb", "copper-monthly-v4/config_monthly.yaml"),
        ("copper_forecast_kaggle_weekly.ipynb", "copper-weekly/config_weekly.yaml"),
    ],
)
def test_private_settings_are_read_without_reaching_the_output_folder(
    notebook, dataset_file, tmp_path
):
    kaggle = tmp_path / "kaggle"
    settings_path = kaggle / "input" / "datasets" / "ferhat00" / dataset_file
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(yaml.safe_dump(SETTINGS), encoding="utf-8")
    (kaggle / "working" / "copper-forecast").mkdir(parents=True)

    cells = json.loads((ROOT / notebook).read_text(encoding="utf-8"))["cells"]
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    (load_settings,) = [source for source in sources if "CONFIG_DATASET_PATH =" in source]
    namespace = {"yaml": yaml}
    exec(load_settings.replace("/kaggle/", f"{kaggle.as_posix()}/"), namespace)

    assert namespace["YCFG"] == SETTINGS
    published = [p for p in (kaggle / "working").rglob("*") if p.is_file()]
    assert published == []
