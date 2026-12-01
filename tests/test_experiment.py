"""Synthetic software fixtures for controls, failure persistence and resume."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pytest
from PIL import Image

from hausavision.cli import main
from hausavision.config import read_config
from hausavision.data import MANIFEST_VERSION
from hausavision.evaluation import read_jsonl
from hausavision.experiment import approve_plan, make_plan, run_experiment
from hausavision.models import InferenceOutput
from hausavision.release import REVISION, image_identity


@pytest.fixture
def synthetic_study(tmp_path):
    def create(*, mode="development", split="validation", batch=1, conditions=None):
        rows = []
        for index, color in enumerate(("navy", "red", "black"), 1):
            with Image.new("RGB", (4, 5), color) as image:
                buffer = BytesIO()
                image.save(buffer, format="PNG")
                image_id = image_identity(image)
            path = tmp_path / f"{index}.png"
            path.write_bytes(buffer.getvalue())
            rows.append({
                "manifest_version": MANIFEST_VERSION, "dataset_revision": REVISION,
                "qa_id": index, "source_split": split, "split": split, "image_id": image_id,
                "image_sha256": sha256(path.read_bytes()).hexdigest(), "image_path": path.name,
                "ques_en": "Synthetic question?", "ans_en": "Synthetic answer.",
                "ques_ha": "Tambayar gwaji?", "ans_ha": "Amsar gwaji.",
                "category": "other",
            })
        manifest = tmp_path / "fixture.jsonl"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        (tmp_path / "provenance.json").write_text(json.dumps({
            "manifest_sha256": {"candidate": sha256(manifest.read_bytes()).hexdigest()},
            "included_rows": {"candidate": {split: len(rows)}},
            "dataset_revision": REVISION,
        }), encoding="utf-8")
        fields = conditions or ["english_image", "hausa_image", "hausa_text_only", "hausa_mismatched_image"]
        path = tmp_path / "config.toml"
        path.write_text(f"""
manifest = "fixture.jsonl"
mode = "{mode}"
split = "{split}"
models = ["qwen"]
conditions = {json.dumps(fields)}
batch_size = {batch}
""", encoding="utf-8")
        return read_config(path), rows
    return create


class SyntheticAdapter:
    device = "cpu"
    dtype = "float32"

    def __init__(self, *, interrupt_at=None, oom_batches=False):
        self.calls = 0
        self.interrupt_at = interrupt_at
        self.oom_batches = oom_batches
        self.closed = False

    def load(self):
        pass

    def generate(self, items, **kwargs):
        self.calls += 1
        if self.calls == self.interrupt_at:
            raise KeyboardInterrupt
        if self.oom_batches and len(items) > 1:
            raise RuntimeError("synthetic out of memory")
        return [
            InferenceOutput("Amsar gwaji." if "Hausa" in item.prompt else "Synthetic answer.",
                            "Amsar gwaji." if "Hausa" in item.prompt else "Synthetic answer.", 3, "eos")
            for item in items
        ]

    def close(self):
        self.closed = True


def test_controls_resume_and_exports(synthetic_study, tmp_path):
    config, _ = synthetic_study()
    plan = make_plan(config)
    assert len(plan.items) == 12
    assert all(item.image is None for item in plan.items if item.condition == "hausa_text_only")
    assert all(item.image["image_id"] != item.row["image_id"] for item in plan.items
               if item.condition == "hausa_mismatched_image")
    output = tmp_path / "runs"
    interrupted = SyntheticAdapter(interrupt_at=3)
    with pytest.raises(KeyboardInterrupt):
        run_experiment(config, output, adapter_factory=lambda *_, **__: interrupted)
    prediction_path = output / "qwen" / "predictions.jsonl"
    assert interrupted.closed
    assert len(read_jsonl(prediction_path)) == 2
    with prediction_path.open("ab") as file:
        file.write(b'{"interrupted":')
    resumed = SyntheticAdapter()
    records = run_experiment(config, output, adapter_factory=lambda *_, **__: resumed)
    assert records[0]["resumed"] == 2
    assert records[0]["predictions"] == {"ok": 12}
    assert resumed.calls == 10 and resumed.closed
    assert len({(row["condition"], row["sample_id"]) for row in read_jsonl(prediction_path)}) == 12
    assert main(["evaluate", str(prediction_path), "--output", str(tmp_path / "scores")]) == 0
    assert (tmp_path / "scores" / "scores.csv").is_file()
    assert main(["figures", str(prediction_path), "--output", str(tmp_path / "figures"), "--replicates", "200"]) == 0
    for extension in ("pdf", "svg", "png", "tex"):
        assert list((tmp_path / "figures").glob(f"*.{extension}"))


def test_oom_retries_one_item_without_changing_decoding(synthetic_study, tmp_path):
    config, _ = synthetic_study(batch=3, conditions=["english_image"])
    adapter = SyntheticAdapter(oom_batches=True)
    result = run_experiment(config, tmp_path / "runs", adapter_factory=lambda *_, **__: adapter)[0]
    predictions = read_jsonl(tmp_path / "runs/qwen/predictions.jsonl")
    assert result["predictions"] == {"ok": 3}
    assert {row["effective_batch_size"] for row in predictions} == {1}
    assert any(event["event"] == "oom_split_retry" for event in read_jsonl(tmp_path / "runs/qwen/events.jsonl"))


def test_confirmatory_requires_and_binds_approval(synthetic_study, tmp_path):
    config, _ = synthetic_study(mode="confirmatory", split="test", conditions=["english_image", "hausa_image"])
    output = tmp_path / "runs"
    with pytest.raises(ValueError, match="requires an approval"):
        run_experiment(config, output)
    regulation = tmp_path / "statistics.toml"
    regulation.write_text("schema_version=1\nreplicates=200\nseed=42\nmin_clusters=2\nrun_test=false\n", encoding="utf-8")
    approval = tmp_path / "approval.json"
    approve_plan(make_plan(config), approval, researcher="synthetic-test-reviewer",
                 protocol_revision="software-test-only", analysis_plan=regulation)
    assert run_experiment(config, output, approval=approval, adapter_factory=lambda *_, **__: SyntheticAdapter())[0]["status"] == "complete"
    assert main(["analyze", str(output / "qwen/predictions.jsonl"), "--confirmatory",
                 "--output", str(tmp_path / "analysis")]) == 0
    prediction_path = output / "qwen/predictions.jsonl"
    original_log = prediction_path.read_text(encoding="utf-8")
    altered = read_jsonl(prediction_path)
    altered[0]["reference"] = "altered after approval"
    prediction_path.write_text("".join(json.dumps(row) + "\n" for row in altered), encoding="utf-8")
    assert main(["analyze", str(prediction_path), "--confirmatory", "--output", str(tmp_path / "altered")]) == 2
    with pytest.raises(ValueError, match="metadata changed"):
        run_experiment(config, output, approval=approval)
    prediction_path.write_text(original_log, encoding="utf-8")
    (tmp_path / "1.png").write_bytes(b"synthetic damaged image")
    with pytest.raises(ValueError, match="image file SHA-256 mismatch"):
        run_experiment(config, output, approval=approval)
    config.path.write_text(config.path.read_text(encoding="utf-8") + "\nseed=17\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        run_experiment(read_config(config.path), output, approval=approval)


def test_image_disjoint_config_rejects_actual_overlap(synthetic_study):
    config, rows = synthetic_study()
    rows[1]["image_id"] = rows[0]["image_id"]
    rows[1]["split"] = "test"
    config.file("manifest").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="cross-split"):
        make_plan(config)
