# Execution and reproducibility

The released reduced-v1 study and its public aggregate verifier are documented alongside the preprint. The local workflows below also cover historical development pilots and optional controls. Use the released protocol and runtime record for the exact experiment reported in the paper. [Publication release](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/releases/tag/v1.0.0) · [Published reproducibility instructions](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/blob/v1.0.0/reproducibility/README.md)

## Local and hosted environments

The base environment from `uv.lock` is sufficient for the dataset, annotations, statistics, figures and tests. Qwen and Gemma E2B use Transformers 5.13.0. InternVL uses Transformers 4.52.1 and the pinned publisher chat code. Use isolated environments for the checkpoints. Record resolved PyTorch/torchvision, CUDA and other dependency versions for each production environment. Use Notebook 13 with the v2 private bundle for the revised bilingual validation pilots. [GPU guide](GPU_EXECUTION_GUIDE.md)

On Colab or Kaggle, upload the revised Notebook 13 separately from the private v2 input bundle. It verifies and extracts the bundle to a writable hosted runtime. Enable Internet access where permitted to load the pinned dependency and model files. Keep any required credentials in platform secrets. The revised pilot inputs are the eight frozen validation QA records and their images. [Colab documentation](https://research.google.com/colaboratory/faq.html) · [Kaggle notebooks documentation](https://www.kaggle.com/docs/notebooks)

Follow the pinned package installation and CUDA probe in Notebook 13 or the GPU guide. Use `configs/gpu-pilot-v2.toml`, batch size one, and one checkpoint per process. Use the broader development configs and full-dataset notebooks only when authorized for a separate workflow. Colab and Kaggle scratch storage can be ephemeral. Copy completed runs and their environment specs to access-controlled persistent storage once no process is writing. Restore the exact directory and environment before resuming. The runner expects local POSIX filesystem locking and persistence.

For separate exploratory work in notebooks 04–06, install an ipykernel in the model environment and select it. For example:

```sh
uv pip install --python .venv-pilot-gemma/bin/python 'ipykernel>=6.29,<8'
.venv-pilot-gemma/bin/python -m ipykernel install --user --name hausavision-gemma --display-name "HausaVision Gemma E2B"
```

Hosted notebooks with a managed kernel can call the isolated interpreter through a shell cell instead. Replace the model key and interpreter for each checkpoint.

```python
from pathlib import Path
import subprocess

root = Path("/path/to/extracted/private-v2/HausaVision")
subprocess.run([
    str(root / ".venv-pilot-gemma/bin/python"), "-m", "hausavision", "run",
    "configs/gpu-pilot-v2.toml", "--model", "gemma", "--output", "runs/gpu-pilot-v2",
], cwd=root, check=True)
```

For notebook 12, `HAUSAVISION_MODEL_PYTHONS` accepts a JSON object mapping model names to their isolated Python executable paths. Set `HAUSAVISION_RUN_MODELS=1` to enable checkpoint loading. Set `HAUSAVISION_PIPELINE_MODE=full`, `HAUSAVISION_CONFIG`, and `HAUSAVISION_APPROVAL` for an approved confirmatory run. Notebook 12 defaults to the eight-item development cohort per condition and keeps weight loading disabled. `HAUSAVISION_ROOT` points at the checkout. Notebook 01–03 accept `HAVQA_SHARD_DIR` and `HAVQA_PREPARED_DIR` for existing data. Notebook 07–11 accept `HAUSAVISION_PREDICTIONS` with one or more prediction paths separated by the operating system's path separator, which is a colon on macOS and Linux. Notebooks 09 and 11 accept `HAUSAVISION_CONFIRMATORY=1` to use the approved manifest and analysis settings.

## Model and control settings

The default run uses greedy decoding, answer-only templates and a seed of 42. Global generation settings live under `[generation]`. Model-specific device, dtype, quantization and batch size are configurable. For a separate exploratory configuration on CUDA, or for a preregistered configuration after validating all settings, use a model runtime table:

```toml
[model_runtime.gemma]
device = "cuda"
dtype = "float16"
quantization = "4bit"
batch_size = 1

[model_generation.gemma]
max_soft_tokens = 280
```

Qwen supports `max_pixels` and InternVL supports `max_tiles` in their matching model generation tables. Install `requirements/cuda-quantization.txt` into the selected CUDA environment before a quantized smoke run. Precision or visual-token changes can affect comparative inference and require an explicit run configuration. The released production configuration ran each full checkpoint in unquantized FP16 on Tesla T4. Alternative quantization and hardware settings require their own validation. Intel macOS has a separate compatibility limit. The InternVL fixture required NumPy 1.x and explicit `PYTORCH_ENABLE_MPS_FALLBACK=1` for a vision operator missing from the tested PyTorch MPS backend. The fallback participates in provenance and changes performance interpretation. [Model verification](model-verification.md)

The development controls use the same Hausa QA and reference with no image or a seeded mismatch from the same split. The prediction log records the original and presented image identities. A performance drop under these manipulations establishes sensitivity to the tested image input. For a translation-pivot experiment, add `translation_pivot` and `hausa_question_english_answer` to the model's conditions and set `translation` to a JSONL artifact. Each row needs the integer `qa_id`, exact `source_question_ha`, actual `question_en`, `source_kind="machine_translation"`, translation `source_id`, and `source_revision`. The direct Hausa-to-English-answer condition holds output language fixed. An English-image baseline is the gold English reference condition.

## Integrity and review

Each preparation keeps official and candidate manifests, source row IDs, image SHA-256, provenance, and an exclusion ledger. The candidate policy gives image assignment priority to the official test, then validation, then train. Supply previously exposed image groups with `prepare --exposed-images` to exclude them from the candidate. Review perceptual duplicates and other exposure before signing off on any final cohort. The preparation pipeline verifies exact identity and image payloads and records heuristic question categories.

Notebook 03 accepts human-authored and clearly marked candidate records, records independent equivalence, naturalness, answer preservation and image alignment, and applies versioned adjudication. Only linked, latest approved candidates enter inference. Videos and generated annotations are outside the HaVQA scope. Notebooks 07–11 can export blinded judgment tasks from real predictions. Keep private mapping files separate from the material shown to reviewers. Freeze rating rubrics, missingness policies, sample design and inference settings before looking at final outcomes.

A confirmatory run requires a generated candidate manifest with matching provenance, a researcher-approved analysis plan and the exact code and checkpoint fingerprint. It preflights every planned image, preserves terminal statuses and checks the plan metadata against scored prediction logs. A corrupted image blocks the run. Ordinary exploratory sessions retain input failures as typed errors. For RQ1/RQ2, the operational match estimate includes terminal inference errors. Complete pairs and best/worst missingness bounds are reported separately. RQ3 uses rates of human-judged semantic non-equivalence, with coverage and unresolved pairs retained. The candidate image-clustered wild bootstrap test is opt-in in the frozen analysis plan. Its assumptions and ability to control error should be checked in development before adoption.

Prediction logs can contain source questions and answers. Reviewer mapping files can contain sensitive pseudonyms. Treat those artifacts like the underlying licensed data and share only authorized aggregates. The public dataset and its image provenance leave pretraining exposure unresolved.

## Manuscript and tables

Run the figures command with all approved sealed model journals and relevant finalized review records. It writes `condition_scores.tex`, `paired_analysis.tex`, and an artifact manifest in a new export directory. Before including tables in the manuscript, verify the output checksums, check that all expected models and contrasts are covered, and review ratings and denominators. For the historical LaTeX scaffold, copy reviewed tables to `paper/build/`. Its build requires a local TeX distribution and uses a pinned ACL style. The authoritative manuscript and its separate build instructions are in the publication repository.

```sh
uv run --locked hausavision figures \
  runs/final/qwen/predictions.jsonl runs/final/gemma/predictions.jsonl \
  runs/final/internvl/predictions.jsonl \
  --confirmatory --dataset-manifest data/prepared/candidate_image_disjoint.jsonl \
  --output artifacts/confirmatory-figures
```

Use `--ratings`, `--pair-ratings`, and `--reviewed-errors` for the endpoints that have relevant finalized decisions. [Official ACL template](https://github.com/acl-org/acl-style-files)

## Development verification

```sh
uv run --locked python -m compileall -q src tools tests
uv run --locked python -m pytest -q
uv run --locked python tools/check_notebooks.py --execute /tmp/hausavision-executed-notebooks
```

The execution tool uses the active Python interpreter's kernel, saves executed copies outside the source notebook directory, and disables model checkpoint loading. Real dataset notebooks require local prepared data or shards. The lightweight tests label synthetic software fixtures and exercise model adapters, interruption and resumption, metric calculations, cluster-aware inference, and publication export. Production inference and human validation have separate evidence requirements.
