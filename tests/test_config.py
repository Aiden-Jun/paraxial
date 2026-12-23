import pytest

from paraxial.config import ROOT, load


def test_loads_chosen_models():
    s = load()
    assert (s.vision_model, s.decision_model) == ("qwen3.5:4b", "d3.1-nano")
    assert s.data_dir.is_absolute()


def test_unknown_key_is_rejected(tmp_path):
    bad = tmp_path / "c.toml"
    bad.write_text('vison_model = "x"\n' + (ROOT / "config.toml").read_text())
    with pytest.raises(ValueError, match="vison_model"):
        load(bad)
