"""Basic tests for feature engineering, cleaning and risk bands."""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import build_features  # noqa: E402
from part_a import clean_subscribers  # noqa: E402


def test_build_features_handles_text_dates_and_cutoff():
    subs = pd.DataFrame({"subscriber_id": ["A", "B"]})
    rech = pd.DataFrame({
        "subscriber_id": ["A", "A", "A"],
        "recharge_date": ["2026-03-21", "2026-04-05", "2026-03-01"],
        "status": ["success", "success", "failed"],
    })
    out = build_features(subs, rech).set_index("subscriber_id")
    assert out.loc["A", "n_success_6m"] == 1       # April row excluded
    assert out.loc["A", "n_failed_6m"] == 1
    assert out.loc["A", "recency_days"] == 10      # 31 Mar minus 21 Mar
    assert pd.isna(out.loc["B", "recency_days"])   # no recharges -> missing
    assert out.loc["B", "n_success_6m"] == 0


def test_clean_subscribers_normalises_values():
    raw = pd.DataFrame({
        "subscriber_id": ["A", "B"],
        "city": [" bangalore ", "Atlantis"],
        "auto_renew": ["y", "No"],
        "age": [34, 250],
    })
    out = clean_subscribers(raw)
    assert out.loc[0, "city"] == "Bengaluru"
    assert pd.isna(out.loc[1, "city"])
    assert list(out["auto_renew"]) == ["Yes", "No"]
    assert pd.isna(out.loc[1, "age"])


def test_derive_risk_band():
    pytest.importorskip("chromadb")   # copilot imports the RAG stack
    pytest.importorskip("pydantic")
    from copilot import derive_risk_band

    assert derive_risk_band(0.45) == "High"
    assert derive_risk_band(0.25) == "Medium"
    assert derive_risk_band(0.05) == "Low"
