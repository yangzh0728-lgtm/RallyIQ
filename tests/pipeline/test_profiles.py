"""Pipeline profiles: own footage turns the stroke residual on; broadcast uses the sequence hit model; unset = defaults."""
import json

import pytest

from rallyiq.pipeline.profiles import config_from_env, profile_config


def test_own_profile_turns_residual_on(monkeypatch):
    monkeypatch.delenv("RALLYIQ_PIPELINE_PROFILE", raising=False)
    monkeypatch.delenv("RALLYIQ_PIPELINE_CONFIG", raising=False)
    assert config_from_env() == {}
    assert config_from_env(profile="broadcast") == {"events": {"hit_model": "seq"}}
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import amateur_hits as AH
    ev = config_from_env(profile="own")["events"]
    assert ev == AH.AMATEUR_BASE  # every own-footage number was measured with these (audit OWN-1)
    assert "hit_model" not in ev and "one_swing_ms" not in ev  # rules hit model; B2 off (dev CI not > 0)
    assert config_from_env({"demo": True}, "own")["demo"] is True
    monkeypatch.setenv("RALLYIQ_PIPELINE_PROFILE", "own")
    assert config_from_env()["strokes"]["residual"] == "auto"


def test_json_override_and_unknown(monkeypatch, tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"strokes": {"sequence": False}}))
    monkeypatch.setenv("RALLYIQ_PIPELINE_PROFILE", "own")
    monkeypatch.setenv("RALLYIQ_PIPELINE_CONFIG", str(p))
    assert config_from_env()["strokes"] == {"residual": "auto", "sequence": False}
    with pytest.raises(ValueError):
        profile_config("nope")
