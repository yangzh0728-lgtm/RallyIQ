"""Pipeline profiles: own footage turns the stroke residual on; broadcast uses the sequence hit model; unset = defaults."""
import json

import pytest

from rallyiq.pipeline.profiles import config_from_env, profile_config


def test_own_profile_turns_residual_on(monkeypatch):
    monkeypatch.delenv("RALLYIQ_PIPELINE_PROFILE", raising=False)
    monkeypatch.delenv("RALLYIQ_PIPELINE_CONFIG", raising=False)
    assert config_from_env() == {}
    assert config_from_env(profile="broadcast") == {"events": {"hit_model": "seq"}}
    assert config_from_env(profile="own")["events"] == {"one_swing_ms": 450.0}  # train_v12 B2; rules hit model stays
    assert "hit_model" not in config_from_env(profile="own")["events"]
    assert config_from_env({"demo": True, "events": {"swing_veto": 0.1}}, "own") == {
        "demo": True, "strokes": {"residual": "auto"}, "events": {"swing_veto": 0.1, "one_swing_ms": 450.0}}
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
