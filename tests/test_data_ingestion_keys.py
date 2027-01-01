"""An API key must never reach the log: notebooks are published with their output.

Guards the fix for the EIA key that the Kaggle notebooks published inside
"404 Client Error ... for url" warnings.
"""
from __future__ import annotations

import logging
import os
import sys

import pytest
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import data_ingestion

EIA_KEY = "k3yEIAk3yEIAk3yEIAk3yEIAk3yEIAk3yEIAk3yE"


def _fetch_eia():
    data_ingestion.fetch_eia(series={"crude_stocks": "PET.WTTSTUS1.W"}, api_key=EIA_KEY)


def _fetch_alpha_vantage():
    data_ingestion.fetch_alpha_vantage(
        commodities={"av_copper": "COPPER"}, api_key="K3YALPHAVANTAGE1"
    )


def _fetch_chile_exports():
    data_ingestion.fetch_chile_copper_exports(bcch_api_key="clave&secreta+1")


def _fetch_fred():
    pytest.importorskip("fredapi")
    # fredapi quotes its URL only when the key makes that URL invalid, as a
    # badly pasted key with a space inside it does.
    data_ingestion.fetch_fred(series={"indpro": "INDPRO"}, fred_api_key="k3yfred k3yfred")


@pytest.mark.parametrize(
    "fetch, logged_forms",
    [
        (_fetch_eia, [EIA_KEY]),
        (_fetch_alpha_vantage, ["K3YALPHAVANTAGE1"]),
        (_fetch_chile_exports, ["clave&secreta+1", "clave%26secreta%2B1"]),
        (_fetch_fred, ["k3yfred k3yfred"]),
    ],
)
def test_failed_connection_log_masks_the_key(fetch, logged_forms, monkeypatch, caplog):
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    # Nothing listens here, so the request fails for real without leaving the machine.
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")

    with caplog.at_level(logging.DEBUG, logger="src.data_ingestion"):
        fetch()

    assert "<redacted>" in caplog.text
    for form in logged_forms:
        assert form not in caplog.text


def test_eia_not_found_log_masks_the_key_and_keeps_the_reason(monkeypatch, caplog):
    def not_found(self, request, **kwargs):
        response = requests.Response()
        response.status_code = 404
        response.reason = "Not Found"
        response.url = request.url
        response.request = request
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", not_found)

    with caplog.at_level(logging.DEBUG, logger="src.data_ingestion"):
        _fetch_eia()

    assert EIA_KEY not in caplog.text
    assert "404 Client Error: Not Found" in caplog.text
    assert "/v2/seriesid/PET.WTTSTUS1.W?api_key=<redacted>" in caplog.text
