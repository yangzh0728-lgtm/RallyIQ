"""Own-footage split (train_v12 audit): locked-test videos are refused unless RALLYIQ_SCORE_TEST=1."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import amateur_hits as AH  # noqa: E402


def test_manifest_splits():
    v = json.loads((ROOT / "evaluation" / "own_split.json").read_text())["videos"]
    assert {x["split"] for x in v.values()} == {"dev", "test", "test_secondary"}
    assert v["own_20250820_7695"]["split"] == "test" and v["own_20260529_0009"]["split"] == "dev"
    assert all(x["split"] == "dev" for x in v.values() if x.get("tag") == "qa6")


def test_refuses_test_keys(monkeypatch):
    monkeypatch.delenv("RALLYIQ_SCORE_TEST", raising=False)
    AH.check_split(["own_20260310_01"])
    with pytest.raises(ValueError):
        AH.check_split(["own_20260310_01", "own_20260420_0255"])
    monkeypatch.setenv("RALLYIQ_SCORE_TEST", "1")
    AH.check_split(["own_20260420_0255"])
