"""The development amendment keeps strict verification for both pilot versions."""

from pathlib import Path

import pytest

from hausavision import data, pilot_revision
from hausavision.config import file_digest, read_config
from hausavision.experiment import make_plan
from hausavision.models import SPECS


ROOT = Path(__file__).resolve().parents[1]


def test_gemma_alias_targets_the_immutable_e2b_checkpoint():
    assert SPECS["gemma"].checkpoint == "google/gemma-4-E2B-it"
    assert SPECS["gemma"].revision == "4adf15748de9e1a0097b6274cee9c15836c41c37"


def test_archival_config_cannot_run_with_current_registry(monkeypatch):
    def unexpected_data_read(*_):
        pytest.fail("An archival plan must be rejected before opening dataset rows")

    monkeypatch.setattr(data, "load_manifest", unexpected_data_read)
    with pytest.raises(ValueError, match="pilot v1 is archival"):
        make_plan(read_config(ROOT / "configs/gpu-pilot.toml"))


def test_v2_rejects_the_wrong_manifest_before_loading_rows(tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    config = configs / pilot_revision.V2_CONFIG
    configs.mkdir()
    config.write_bytes((ROOT / "configs" / config.name).read_bytes())
    manifest = read_config(config).file("manifest")
    manifest.parent.mkdir(parents=True)
    manifest.write_text("fixture manifest that must never be parsed", encoding="utf-8")

    def unexpected_data_read(*_):
        pytest.fail("A mismatched pilot manifest must be rejected before opening dataset rows")

    monkeypatch.setattr(data, "load_manifest", unexpected_data_read)
    with pytest.raises(ValueError, match="exact eight-example validation-only manifest"):
        make_plan(read_config(config))


def test_archived_verifier_checks_both_hashes_before_launch(tmp_path, monkeypatch):
    predictions = tmp_path / "predictions.jsonl"
    seal = predictions.with_name("complete.json")
    seal.write_text("software-only fixture seal", encoding="utf-8")
    bundle = tmp_path / "bundle.tar.gz"
    bundle.write_bytes(b"software-only fixture, not an archived verifier")

    def unexpected_subprocess(*_, **__):
        pytest.fail("Untrusted archived source must never execute")

    monkeypatch.setattr(pilot_revision.subprocess, "run", unexpected_subprocess)
    with pytest.raises(ValueError, match="original Qwen v1 seal"):
        pilot_revision.verify_qwen_v1(predictions, bundle, None)
    with pytest.raises(ValueError, match="completion seal does not match"):
        pilot_revision.verify_qwen_v1(predictions, bundle, "a" * 64)
    with pytest.raises(ValueError, match="original v1 transfer bundle"):
        pilot_revision.verify_qwen_v1(predictions, bundle, file_digest(seal))
    with pytest.raises(ValueError, match="Supply both"):
        list(pilot_revision.verify_pilot_inputs([predictions], bundle, None))
