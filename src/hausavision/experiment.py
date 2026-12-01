"""Controlled experiment construction, pinned run provenance, and durable prediction storage."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
from typing import Any

from .config import RunConfig, canonical_json, file_digest, object_digest

PROMPT_VERSION = "concise-v1"


def prompt_for(question: str, language: str, has_image: bool) -> str:
    language_name = {"en": "English", "ha": "Hausa"}[language]
    task = "Answer the question using the provided image." if has_image else "Answer the question."
    return f"{task} Respond briefly in {language_name}. Provide only the final answer. Question: {question}"


@dataclass(frozen=True)
class Item:
    row: dict
    condition: str
    question: str
    requested_language: str
    image: dict | None
    variant: dict | None = None
    translation: dict | None = None

    @property
    def sample_id(self) -> str:
        return str(self.variant["variant_id"]) if self.variant else str(self.row["qa_id"])

    @property
    def key(self) -> tuple[str, str]:
        return self.condition, self.sample_id

    def fields(self) -> dict:
        row = self.row
        return {
            "condition": self.condition,
            "sample_id": self.sample_id,
            "qa_id": row["qa_id"],
            "image_id": row["image_id"],
            "presented_image_id": self.image["image_id"] if self.image else None,
            "source_split": row["source_split"],
            "split": row["split"],
            "dataset_revision": row["dataset_revision"],
            "category": row["category"],
            "question": self.question,
            "input_language": "en" if self.condition in ("english_image", "english_question_hausa_answer", "translation_pivot") else "ha",
            "requested_language": self.requested_language,
            "reference": row[f"ans_{self.requested_language}"],
            "variant_type": self.variant.get("variant_type") if self.variant else None,
            "severity": self.variant.get("severity") if self.variant else None,
            "validation_status": "validated" if self.variant else None,
            "variant_provenance": self.variant,
            "translation_provenance": self.translation,
            "prompt": prompt_for(self.question, self.requested_language, self.image is not None),
        }


@dataclass(frozen=True)
class Plan:
    config: RunConfig
    manifest: Path
    inputs: dict[str, str]
    items: tuple[Item, ...]

    def description(self) -> dict:
        return {
            "mode": self.config.mode,
            "models": self.config.values["models"],
            "counts_per_model": dict(Counter(item.condition for item in self.items)),
            "input_sha256": self.inputs,
            "plan_sha256": object_digest([item.fields() for item in self.items]),
        }


def _image_derangement(rows: list[dict], seed: int) -> dict:
    images = {}
    for row in rows:
        images.setdefault(row["image_id"], row)
    keys = sorted(images)
    if len(keys) < 2:
        raise ValueError("Mismatched-image control requires at least two image groups in the split")
    random.Random(seed).shuffle(keys)
    return {key: images[keys[(index + 1) % len(keys)]] for index, key in enumerate(keys)}


def _read_translation(path: Path, rows: dict) -> dict:
    translated = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            entry = json.loads(line)
            qa_id = entry["qa_id"]
            if qa_id in translated or qa_id not in rows:
                raise ValueError(f"Unexpected or duplicate translation QA ID {qa_id}")
            if (
                entry.get("source_question_ha") != rows[qa_id]["ques_ha"]
                or not isinstance(entry.get("question_en"), str)
                or not entry["question_en"].strip()
                or entry.get("source_kind") != "machine_translation"
                or not entry.get("source_id")
                or not entry.get("source_revision")
            ):
                raise ValueError(f"Invalid translation provenance for {qa_id}")
            translated[qa_id] = entry
    return translated


def make_plan(config: RunConfig) -> Plan:
    from . import annotations, data

    manifest = config.file("manifest")
    assert manifest is not None
    inputs = {"manifest": file_digest(manifest)}
    rows = data.load_manifest(manifest)
    values = config.values
    if config.mode == "confirmatory":
        provenance_path = data.manifest_paths(manifest.parent)["provenance"]
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if (
            provenance.get("manifest_sha256", {}).get("candidate") != inputs["manifest"]
            or provenance.get("included_rows", {}).get("candidate") != dict(Counter(row["split"] for row in rows))
            or {row["dataset_revision"] for row in rows} != {provenance.get("dataset_revision")}
        ):
            raise ValueError("Confirmatory manifest must match the prepared candidate dataset provenance")
        inputs["dataset_provenance"] = file_digest(provenance_path)
    image_splits = {}
    by_id = {}
    for row in rows:
        image_splits.setdefault(row["image_id"], set()).add(row["split"])
        if row["qa_id"] in by_id:
            raise ValueError(f"Duplicate manifest QA ID {row['qa_id']}")
        by_id[row["qa_id"]] = row
    if values["dataset_mode"] == "image_disjoint" and any(len(splits) > 1 for splits in image_splits.values()):
        raise ValueError("Image-disjoint manifest contains cross-split image groups")
    if values["dataset_mode"] == "official" and any(row["split"] != row["source_split"] for row in rows):
        raise ValueError("Official evaluation cannot reassign the publisher's splits")
    split_rows = [row for row in rows if row["split"] == values["split"]]
    if not split_rows:
        raise ValueError("Selected split has no usable records")
    split_rows.sort(key=lambda row: row["qa_id"])
    selected = split_rows
    if values.get("limit") is not None:
        selected = random.Random(values["seed"]).sample(split_rows, min(values["limit"], len(split_rows)))
        selected.sort(key=lambda row: row["qa_id"])
    selected_ids = {row["qa_id"] for row in selected}
    conditions = values["conditions"]
    variants = []
    if "hausa_variant" in conditions:
        variant_path = config.file("variants")
        if variant_path is None:
            raise ValueError("hausa_variant needs a reviewed annotation ledger")
        inputs["variants"] = file_digest(variant_path)
        types = values.get("variant_types")
        variants = [
            variant for variant in annotations.load_approved_variants(variant_path, rows)
            if variant["qa_id"] in selected_ids and (types is None or variant["variant_type"] in types)
        ]
        if not variants:
            raise ValueError("No approved variants match the selected cohort and variant types")
    translations = {}
    if "translation_pivot" in conditions:
        translation_path = config.file("translation")
        if translation_path is None:
            raise ValueError("translation_pivot needs an explicit translation artifact")
        inputs["translation"] = file_digest(translation_path)
        translations = _read_translation(translation_path, by_id)
        if selected_ids - translations.keys():
            raise ValueError("Translation artifact does not cover the whole selected cohort")
    mismatches = _image_derangement(split_rows, values["seed"]) if "hausa_mismatched_image" in conditions else {}
    items = []
    modes = {
        "english_image": ("en", "en"),
        "hausa_image": ("ha", "ha"),
        "hausa_text_only": ("ha", "ha"),
        "hausa_mismatched_image": ("ha", "ha"),
        "hausa_question_english_answer": ("ha", "en"),
        "english_question_hausa_answer": ("en", "ha"),
    }
    for condition in conditions:
        if condition == "hausa_variant":
            for variant in sorted(variants, key=lambda record: record["variant_id"]):
                row = by_id[variant["qa_id"]]
                items.append(Item(row, condition, variant["question"], "ha", row, variant=variant))
            continue
        for row in selected:
            image = row
            if condition == "hausa_text_only":
                image = None
            elif condition == "hausa_mismatched_image":
                image = mismatches[row["image_id"]]
            if condition == "translation_pivot":
                translation = translations[row["qa_id"]]
                items.append(Item(row, condition, translation["question_en"], "en", row, translation=translation))
            else:
                question_language, response_language = modes[condition]
                items.append(Item(row, condition, row[f"ques_{question_language}"], response_language, image))
    if len({item.key for item in items}) != len(items):
        raise ValueError("Experiment plan contains duplicate planned keys")
    return Plan(config, manifest, inputs, tuple(items))


def _source_digest() -> str:
    path = Path(__file__).parent
    return object_digest({file.relative_to(path).as_posix(): file_digest(file) for file in sorted(path.rglob("*.py"))})


def _study_fingerprint(plan: Plan) -> dict:
    from .models import SPECS

    return {
        "configuration_sha256": file_digest(plan.config.path),
        "configuration_effective_sha256": object_digest(plan.config.values),
        "inputs": plan.inputs,
        "plan_sha256": plan.description()["plan_sha256"],
        "source_sha256": _source_digest(),
        "checkpoints": {
            key: {"id": SPECS[key].checkpoint, "revision": SPECS[key].revision} for key in plan.config.values["models"]
        },
        "prompt_version": PROMPT_VERSION,
    }


def _time() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", encoding="utf-8") as file:
        file.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())
    tmp.replace(path)


def approve_plan(plan: Plan, output: Path, *, researcher: str, protocol_revision: str, analysis_plan: Path) -> dict:
    from .config import read_analysis_plan

    if plan.config.mode != "confirmatory" or not researcher.strip() or not protocol_revision.strip():
        raise ValueError("Approval needs a confirmatory plan, a researcher ID and a frozen protocol revision")
    approval = {
        "researcher": researcher,
        "protocol_revision": protocol_revision,
        "approved_at": _time(),
        "study": _study_fingerprint(plan),
        "analysis": read_analysis_plan(analysis_plan),
        "analysis_plan_sha256": file_digest(analysis_plan),
    }
    if output.exists():
        raise FileExistsError(f"Approval already exists at {output}")
    _atomic_json(output, approval)
    return approval


def _validate_approval(plan: Plan, approval: Path | None) -> dict | None:
    if plan.config.mode != "confirmatory":
        if approval is not None:
            raise ValueError("Approval files apply only to confirmatory runs")
        return None
    if approval is None:
        raise ValueError("Confirmatory run requires an approval file for this exact plan")
    content = json.loads(approval.read_text(encoding="utf-8"))
    if (
        content.get("study") != _study_fingerprint(plan)
        or not content.get("researcher")
        or not content.get("protocol_revision")
        or not content.get("approved_at")
        or not content.get("analysis")
        or not content.get("analysis_plan_sha256")
    ):
        raise ValueError("Approval does not match the frozen inputs, code and checkpoints")
    return {"sha256": file_digest(approval), "snapshot": content}


@contextmanager
def _locked_directory(path: Path) -> Iterator[None]:
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A worker already holds this run directory {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _append(path: Path, records: list[dict]) -> None:
    if not records:
        return
    lines = "".join(canonical_json(record) + "\n" for record in records)
    with path.open("ab") as file:
        file.write(lines.encode("utf-8"))
        file.flush()
        os.fsync(file.fileno())


def _completed(path: Path, run_id: str, planned: dict[tuple[str, str], dict]) -> set[tuple[str, str]]:
    keys = set()
    if not path.exists():
        return keys
    with path.open("r+b") as file:
        while True:
            offset = file.tell()
            line = file.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # A write interrupted before its line delimiter has no committed record.
                file.truncate(offset)
                file.flush()
                os.fsync(file.fileno())
                break
            record = json.loads(line)
            key = record["condition"], record["sample_id"]
            if key in keys or key not in planned or record["run_id"] != run_id or record["status"] not in ("ok", "error"):
                raise ValueError(f"Invalid or duplicate persisted prediction key {key}")
            expected = planned[key]
            if any(field not in record or record[field] != value for field, value in expected.items()):
                raise ValueError(f"Persisted item metadata changed for {key}")
            keys.add(key)
    return keys


def _git_metadata() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        changed = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
        return {"commit": commit, "dirty": bool(changed)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _runtime_metadata() -> dict:
    versions = {}
    for distribution in importlib.metadata.distributions():
        if name := distribution.metadata.get("Name"):
            versions[name.casefold()] = distribution.version
    flags = ("PYTORCH_ENABLE_MPS_FALLBACK", "PYTHONHASHSEED", "CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG")
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions,
            "runtime_flags": {flag: os.environ.get(flag) for flag in flags}}


def _safe_error(error: Exception) -> str:
    text = re.sub(r"hf_[A-Za-z0-9]+", "[redacted]", str(error))
    return re.sub(r"(https?://[^\s?]+)\?[^\s]+", r"\1?[redacted]", text)[:2000]


def _status_count(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        return dict(Counter(json.loads(line)["status"] for line in file))


def run_experiment(
    config: RunConfig,
    output_root: Path,
    *,
    model: str | None = None,
    approval: Path | None = None,
    adapter_factory: Callable[..., Any] | None = None,
) -> list[dict]:
    """Run one model at a time and resume missing keys under the exact stored configuration."""
    from .models import create_adapter

    plan = make_plan(config)
    approval_record = _validate_approval(plan, approval)
    if config.mode == "confirmatory":
        from .data import load_image

        images = {item.image["image_path"]: item.image for item in plan.items if item.image}
        for row in images.values():
            with load_image(row, plan.manifest):
                pass
    model_keys = [model] if model is not None else config.values["models"]
    if not all(key in config.values["models"] for key in model_keys):
        raise ValueError("Requested model is absent from the frozen configuration")
    fingerprint = _study_fingerprint(plan)
    factory = adapter_factory or create_adapter
    results = []
    for key in model_keys:
        path = output_root / key
        with _locked_directory(path):
            results.append(_run_model(plan, path, key, fingerprint, approval_record, factory))
    return results


def _seed_runtime(seed: int) -> None:
    random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


def _memory(device: str = "auto", *, reset_peak: bool = False) -> dict:
    from .models import cuda_memory

    return cuda_memory(device, reset_peak=reset_peak)


def _run_model(plan, path, model, fingerprint, approval_record, factory) -> dict:
    config = plan.config
    values = config.values
    runtime = config.runtime_for(model)
    planned = {item.key: item.fields() for item in plan.items}
    snapshot = {
        "schema_version": 1,
        "study": fingerprint,
        "configuration": values,
        "model": model,
        "approval": approval_record,
        "runtime": _runtime_metadata(),
        "planned": len(plan.items),
        "prediction_keys_sha256": object_digest(sorted(planned)),
        "planned_record_fields": sorted(next(iter(planned.values()))),
        "planned_records_sha256": object_digest([planned[key] for key in sorted(planned)]),
    }
    run_id = object_digest(snapshot)
    manifest_path = path / "run.json"
    predictions = path / "predictions.jsonl"
    events = path / "events.jsonl"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved.get("snapshot") != snapshot or saved.get("run_id") != run_id:
            raise ValueError(f"Run configuration or software changed for {path}; choose a new output directory")
    elif predictions.exists():
        raise ValueError(f"Prediction log has no run manifest at {path}")
    else:
        _atomic_json(manifest_path, {"run_id": run_id, "snapshot": snapshot, "git": _git_metadata(), "started_at": _time()})
    completed = _completed(predictions, run_id, planned)
    remaining = [item for item in plan.items if item.key not in completed]
    common = {
        "run_id": run_id,
        "run_mode": config.mode,
        "model": model,
        "checkpoint": fingerprint["checkpoints"][model]["id"],
        "model_revision": fingerprint["checkpoints"][model]["revision"],
        "manifest_sha256": plan.inputs["manifest"],
        "approval_sha256": approval_record["sha256"] if approval_record else None,
        "prompt_version": PROMPT_VERSION,
    }
    summary = {"model": model, "run_id": run_id, "path": str(path), "planned": len(plan.items), "resumed": len(completed)}
    if not remaining:
        return summary | {"status": "complete", "predictions": _status_count(predictions)}

    adapter = None
    try:
        _seed_runtime(values["seed"])
        adapter = factory(model, device=runtime["device"], dtype=runtime["dtype"], quantization=runtime["quantization"])
        adapter.load()
        resolved = {
            key: str(getattr(adapter, key))
            for key in ("device", "dtype", "quantization") if getattr(adapter, key, None) is not None
        }
        execution = resolved | {"accelerator": _accelerator_identity()}
        execution_path = path / "execution.json"
        if execution_path.exists():
            if json.loads(execution_path.read_text(encoding="utf-8")) != execution:
                raise ValueError(f"Resolved hardware or model execution settings changed for {path}")
        else:
            _atomic_json(execution_path, execution)
        _append(events, [{"time": _time(), "event": "model_loaded", "execution": execution, "memory": _memory(resolved.get("device", "auto"))}])
        common |= {"execution": execution}
    except Exception as exc:
        _append(events, [{"time": _time(), "event": "model_load_error", "error_type": type(exc).__name__, "error": _safe_error(exc)}])
        if adapter is not None:
            adapter.close()
        return summary | {"status": "load_error", "error": _safe_error(exc), "predictions": _status_count(predictions)}

    try:
        batch_size = runtime["batch_size"]
        for start in range(0, len(remaining), batch_size):
            batch = remaining[start:start + batch_size]
            _execute_batch(adapter, batch, plan, common, predictions, events)
    finally:
        adapter.close()
    final = _completed(predictions, run_id, planned)
    if len(final) != len(plan.items):
        raise RuntimeError("Run ended with missing prediction keys")
    counts = _status_count(predictions)
    _append(events, [{"time": _time(), "event": "run_completed", "prediction_status": counts}])
    return summary | {"status": "complete", "predictions": counts}


def _accelerator_identity() -> dict:
    try:
        import torch
    except ImportError:
        return {"torch": None}
    return {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "devices": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        "mps": torch.backends.mps.is_available(),
    }


def _is_oom(exc: Exception) -> bool:
    message = str(exc).casefold()
    return "outofmemory" in type(exc).__name__.casefold() or "out of memory" in message or "mps backend out of memory" in message


def _execute_batch(adapter, batch, plan, common, predictions, events) -> None:
    from time import perf_counter

    from . import data
    from .models import InferenceInput

    ready = []
    failures = []
    for item in batch:
        try:
            image = data.load_image(item.image, plan.manifest) if item.image else None
        except (OSError, ValueError) as exc:
            if plan.config.mode == "confirmatory":
                for _, entry in ready:
                    if entry.image is not None:
                        entry.image.close()
                _append(events, [{"time": _time(), "event": "input_integrity_error", "sample_id": item.sample_id,
                                  "error": _safe_error(exc)}])
                raise RuntimeError("Confirmatory run halted on an invalid input image") from exc
            failures.append(_failure(item, common, exc, "input_error"))
            continue
        ready.append((item, InferenceInput(prompt_for(item.question, item.requested_language, image is not None), image)))
    _append(predictions, failures)
    if not ready:
        return

    generation = plan.config.generation_for(common["model"])
    if generation["do_sample"]:
        seed_material = [plan.config.values["seed"], common["model"], *ready[0][0].key]
        _seed_runtime(int(object_digest(seed_material)[:8], 16))
    memory_device = common["execution"].get("device", "auto")
    _memory(memory_device, reset_peak=True)
    start = perf_counter()
    failure = None
    try:
        outputs = adapter.generate([entry for _, entry in ready], **generation)
        if len(outputs) != len(ready):
            raise RuntimeError(f"Adapter returned {len(outputs)} outputs for {len(ready)} inputs")
    except Exception as exc:
        failure = (type(exc).__name__, _safe_error(exc), _is_oom(exc))
    finally:
        for _, entry in ready:
            if entry.image is not None:
                entry.image.close()
    elapsed = perf_counter() - start
    if failure is not None:
        failure_type, error, is_oom = failure
        if is_oom and len(ready) > 1:
            import gc

            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except ImportError:
                pass
            _append(events, [{"time": _time(), "event": "oom_split_retry", "batch_size": len(ready), "error": error}])
            retry_items = [item for item, _ in ready]
            middle = len(retry_items) // 2
            _execute_batch(adapter, retry_items[:middle], plan, common, predictions, events)
            _execute_batch(adapter, retry_items[middle:], plan, common, predictions, events)
        else:
            _append(predictions, [
                item.fields() | common | {
                    "status": "error", "stage": "out_of_memory" if is_oom else "generation_error",
                    "error_type": failure_type, "error": error, "answer": None, "raw_output": None,
                    "batch_elapsed_seconds": elapsed, "effective_batch_size": len(ready), "timestamp": _time(),
                }
                for item, _ in ready
            ])
        return
    memory = _memory(memory_device)
    elapsed = perf_counter() - start
    _append(predictions, [
        item.fields() | common | {
            "status": "ok",
            "raw_output": result.raw_output,
            "answer": result.answer,
            "generated_tokens": result.generated_tokens,
            "finish_reason": result.finish_reason,
            "batch_elapsed_seconds": elapsed,
            "effective_batch_size": len(ready),
            "memory": memory,
            "timestamp": _time(),
        }
        for (item, _), result in zip(ready, outputs, strict=True)
    ])


def _failure(item: Item, common: dict, exc: Exception, stage: str) -> dict:
    return item.fields() | common | {
        "status": "error", "stage": stage, "error_type": type(exc).__name__, "error": _safe_error(exc),
        "answer": None, "raw_output": None, "timestamp": _time(),
    }
