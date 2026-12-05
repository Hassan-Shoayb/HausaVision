"""Verify Qwen v1 with its original source and reconcile it with the v2 pilot."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from .config import RunConfig, file_digest, object_digest
from .evidence import VerifiedRun, verify_run

V1_BUNDLE_SHA256 = "9aa2dc860755e0e9384f679ed02666c26c7e72f90fa7060792b4940eaaa5e5e6"
V1_CONFIG_SHA256 = "b42e765059b10eaeade5b3995e89f64c563609a77123994997180050c8bf6702"
V1_SOURCE_SHA256 = "fdd72d40b97abc982f14f3597189c8869b33c32ee8e2865933e0a6a7325c76fc"
V2_CONFIG = "gpu-pilot-v2.toml"
V2_CONFIG_SHA256 = "4fc1e9a6e77499bccf67775769c1d1935cfdd370a655fd1010ae124df7227ff7"
V2_MANIFEST = "../data/pilot-validation/candidate_image_disjoint.jsonl"
PILOT_MANIFEST_SHA256 = "adc42d3dc1153c1cb34dd3625146e072377821c1756a195f078c35ac20b72a5e"
PILOT_COHORT_SHA256 = "0ef64ac8c7b09f095173df79bd8d3fdd398818567d5b2282e1f7f53d5cbe7838"
PILOT_COUNTS = {"english_image": 8, "hausa_image": 8}

_ARCHIVED_VERIFIER = """
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from hausavision.evidence import verify_run
try:
    run = verify_run(Path(sys.argv[2]), seal_sha256=sys.argv[3])
except (KeyError, OSError, ValueError) as error:
    sys.exit(str(error))
print(json.dumps(vars(run), ensure_ascii=False))
"""


def check_pilot_config(config: RunConfig, manifest: Path) -> None:
    configuration_sha256 = file_digest(config.path)
    if configuration_sha256 == V1_CONFIG_SHA256:
        raise ValueError("The E4B pilot v1 is archival. Use the original v1 bundle to reproduce it or select gpu-pilot-v2.toml.")
    if config.path.name == V2_CONFIG and (
        configuration_sha256 != V2_CONFIG_SHA256 or config.mode != "development" or config.values["split"] != "validation"
        or config.values["manifest"] != V2_MANIFEST or file_digest(manifest) != PILOT_MANIFEST_SHA256
    ):
        raise ValueError("Pilot v2 requires the exact eight-example validation-only manifest from the v2 bundle")


def verify_qwen_v1(predictions: Path, bundle: Path, seal_sha256: str | None) -> VerifiedRun:
    """Use a checksum-pinned copy of the original verifier, with an explicit original seal."""
    if not isinstance(seal_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", seal_sha256):
        raise ValueError("Provide the original Qwen v1 seal SHA-256")
    if file_digest(predictions.with_name("complete.json")) != seal_sha256:
        raise ValueError("Qwen v1 completion seal does not match the supplied SHA-256")
    content = bundle.read_bytes()
    if sha256(content).hexdigest() != V1_BUNDLE_SHA256:
        raise ValueError("Qwen v1 requires the original v1 transfer bundle with its pinned SHA-256")
    prefix = PurePosixPath("HausaVision/src/hausavision")
    with TemporaryDirectory(prefix="hausavision-v1-verifier-") as temporary:
        source = Path(temporary) / "src"
        with tarfile.open(fileobj=BytesIO(content), mode="r:gz") as archive:
            for member in archive.getmembers():
                path = PurePosixPath(member.name)
                if path.is_relative_to(prefix) and path.suffix == ".py":
                    if not member.isfile() or ".." in path.parts:
                        raise ValueError("Unexpected v1 verifier source member")
                    target = source / "hausavision" / path.relative_to(prefix)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as upstream, target.open("xb") as output:
                        output.write(upstream.read())
        result = subprocess.run(
            [sys.executable, "-I", "-c", _ARCHIVED_VERIFIER, str(source), str(predictions.resolve()), seal_sha256],
            check=False, capture_output=True, text=True, encoding="utf-8",
        )
    if result.returncode:
        raise ValueError(f"Archived Qwen v1 verification failed: {result.stderr.strip()}")
    verified = VerifiedRun(**json.loads(result.stdout))
    snapshot = verified.manifest["snapshot"]
    study = snapshot["study"]
    from .models import SPECS

    if (
        snapshot["model"] != "qwen" or snapshot["configuration"]["mode"] != "development"
        or snapshot["configuration"]["split"] != "validation"
        or study["source_sha256"] != V1_SOURCE_SHA256 or study["configuration_sha256"] != V1_CONFIG_SHA256
        or study["inputs"] != {"manifest": PILOT_MANIFEST_SHA256} or study["plan_sha256"] != PILOT_COHORT_SHA256
        or study["checkpoints"]["qwen"] != {"id": SPECS["qwen"].checkpoint, "revision": SPECS["qwen"].revision}
        or study["checkpoints"]["gemma"] != {
            "id": "google/gemma-4-E4B-it", "revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        }
    ):
        raise ValueError("Historical evidence must be the original sealed Qwen development pilot")
    return verified


def verify_pilot_inputs(paths: list[Path], v1_bundle: Path | None, v1_seal_sha256: str | None):
    if (v1_bundle is None) != (v1_seal_sha256 is None):
        raise ValueError("Supply both the original Qwen v1 transfer bundle and its seal")
    legacy_path = None
    if v1_bundle is not None:
        matches = [path for path in paths if file_digest(path.with_name("complete.json")) == v1_seal_sha256]
        if len(matches) != 1:
            raise ValueError("Supply exactly one pilot journal matching the specified Qwen v1 seal")
        legacy_path = matches[0]
    for path in paths:
        if path == legacy_path:
            yield path, verify_qwen_v1(path, v1_bundle, v1_seal_sha256), "qwen_v1_archived_verifier"
        else:
            yield path, verify_run(path), "current_verifier"


def compare_pilots(
    config: RunConfig, paths: list[Path], *, v1_bundle: Path | None = None, v1_seal_sha256: str | None = None,
) -> dict:
    """Reconcile the exact development cohort while preserving each run's frozen study."""
    from .evaluation import evaluate_predictions, summarize_scores
    from .experiment import _study_fingerprint, make_plan

    if config.path.name != V2_CONFIG:
        raise ValueError("The pilot comparison requires configs/gpu-pilot-v2.toml")
    plan = make_plan(config)
    study = _study_fingerprint(plan)
    planned = {item.key: item.fields() for item in plan.items}
    if study["plan_sha256"] != PILOT_COHORT_SHA256 or plan.description()["counts_per_model"] != PILOT_COUNTS:
        raise ValueError("Revised pilot does not reproduce the original bilingual development cohort")
    runs, scores = {}, []
    for _, run, verification in verify_pilot_inputs(paths, v1_bundle, v1_seal_sha256):
        snapshot = run.manifest["snapshot"]
        original_study = snapshot["study"]
        model = snapshot["model"]
        counts = run.summary["by_condition"]
        if model in runs or model not in study["checkpoints"]:
            raise ValueError("Provide at most one accepted pilot attempt per selected model")
        if verification == "qwen_v1_archived_verifier":
            original = RunConfig(config.path, snapshot["configuration"])
            if (
                original.runtime_for("qwen") != config.runtime_for("qwen")
                or original.generation_for("qwen") != config.generation_for("qwen")
                or original_study["prompt_version"] != study["prompt_version"]
                or original_study["checkpoints"]["qwen"] != study["checkpoints"]["qwen"]
            ):
                raise ValueError("The archived Qwen checkpoint or execution protocol differs from pilot v2")
        elif original_study != study:
            raise ValueError("New pilot journals must match the exact v2 study")
        actual = {(row["condition"], row["sample_id"]): row for row in run.records}
        if (
            actual.keys() != planned.keys()
            or any({key: actual[slot][key] for key in item} != item for slot, item in planned.items())
            or set(counts) != set(PILOT_COUNTS)
            or any(row["ok"] + row["error"] != PILOT_COUNTS[key] or not row["usable"] for key, row in counts.items())
        ):
            raise ValueError("Pilot must match all 16 development slots and produce a usable answer in each language")
        runs[model] = {
            "verification": verification, "summary": run.summary, "execution": run.execution,
            "original_study": original_study,
        }
        scores.extend(evaluate_predictions(run.records))
    return {
        "schema_version": 1, "scope": "development_validation_pilot_only", "amendment": "gemma_e2b_pilot_v2",
        "revised_study": study, "revised_study_sha256": object_digest(study),
        "runs": runs, "models_pending": sorted(study["checkpoints"].keys() - runs.keys()),
        "lexical_metrics_descriptive_only": summarize_scores(scores),
    }
