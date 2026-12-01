"""Unit tests for SystemConfig serialization and path creation."""

from src.config import PathConfig, SystemConfig


def test_system_config_json_roundtrip(tmp_path):
    cfg = SystemConfig(paths=PathConfig(root=tmp_path))
    cfg.paths.ensure_all()
    cfg_file = tmp_path / "config.json"
    cfg.save_json(cfg_file)
    loaded = SystemConfig.load_json(cfg_file)
    assert loaded.audio.sample_rate == cfg.audio.sample_rate
    assert loaded.model.primary_model == cfg.model.primary_model
    assert loaded.alert.default_zone == "WARNING ZONE"
