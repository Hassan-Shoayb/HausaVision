# HausaVision

HausaVision evaluates bilingual Hausa and English visual question answering on HaVQA. Its current checkpoints are Qwen3.5-4B, Gemma 4 E2B instruction-tuned, and InternVL3.5-4B Instruct. Its pipeline prepares image-disjoint candidate manifests, runs pinned checkpoints, manages reviewed Hausa question variants, and produces paired evaluation reports. The development amendment documents why Gemma E2B replaced E4B. [Development protocol amendment](docs/PROTOCOL_AMENDMENT_GEMMA_E2B.md)

The pinned release contains 6,020 QA records. The default prepared snapshot contains 4,812/602/602 usable official train/validation/test rows and 4,779/437/602 candidate image-disjoint rows. Mixed publisher splits are available for exploratory comparison. The candidate status is deliberate. The researcher must resolve near duplicates and prior exposure before freezing a holdout. [Dataset verification](docs/dataset-verification.md)

## Start on CPU

Use Python 3.11–3.13 and uv. Run these commands from the checkout.

```sh
uv sync --locked --python 3.12
uv run --locked hausavision doctor
uv run --locked python -m pytest -q
uv run --locked python tools/check_notebooks.py
```

For this development pilot, use the private v2 transfer input and its isolated eight-image validation manifest. The general `download` and `prepare` commands process the complete dataset and belong in separately authorized data preparation. The datasource and full checkpoint caches stay outside version control. [Dataset verification](docs/dataset-verification.md) · [GPU execution guide](docs/GPU_EXECUTION_GUIDE.md)

## Run model development checks

Use the current [Notebook 13](notebooks/13_gpu_bilingual_pilot.ipynb) and the v2 private transfer bundle. Start a separate NVIDIA CUDA session and environment for each checkpoint. Set `MODEL = "gemma"` to run E2B and `MODEL = "internvl"` for the remaining InternVL pilot. Both use the same eight frozen validation images and the two image-present conditions. The Qwen archive retains its original v1 run identity. [Exact GPU instructions and Qwen carry-forward](docs/GPU_EXECUTION_GUIDE.md)

Repeat an identical command to resume it. Each model directory contains a frozen `run.json`, resolved hardware in `execution.json`, incremental `predictions.jsonl`, and load or failure events. Finalized runs add `complete.json`. Run `hausavision verify` on the prediction journal and record the seal checksum separately. Use a new output directory when changing the configuration. A model load failure leaves the cohort incomplete. Terminal inference errors remain in the prediction log and operational scoring denominator. Exact data-integrity errors halt confirmatory runs.

[Execution and reproducibility guide](docs/execution.md) · [Model integration audit](docs/model-verification.md)

## Score and report

Use real saved prediction logs that match the current source and study configuration. The following commands illustrate a new v2 run after Gemma E2B returns and passes verification. Use the explicit carry-forward route in the GPU guide when incorporating the earlier Qwen run.

```sh
uv run --locked hausavision evaluate runs/gpu-pilot-v2/gemma/predictions.jsonl --output artifacts/development-scores
uv run --locked hausavision analyze runs/gpu-pilot-v2/gemma/predictions.jsonl --output artifacts/development-analysis
uv run --locked hausavision figures runs/gpu-pilot-v2/gemma/predictions.jsonl \
  --dataset-manifest data/pilot-validation/candidate_image_disjoint.jsonl --output artifacts/development-figures
```

The evaluator exports CSV and the figure pipeline exports PDF, SVG, PNG, CSV, and LaTeX. Supply additional completed prediction logs for model comparisons. Human semantic correctness, answer-language compliance, paraphrase equivalence, and error labels require separate reviewed judgments. The workflow in notebooks 03 and 07–11 keeps these distinct from automatic lexical scores.

## Freeze a final experiment

`configs/confirmatory-bilingual.toml` covers the English and Hausa baseline. `configs/confirmatory.toml` also requires the versioned human-review ledger at `data/annotations/ledger.json`. Before author approval, verify one full-checkpoint bilingual validation pilot per selected model, including the Qwen v1 carry-forward verification if used. Record prior exposure and research decisions, and specify final pilot-tested precision and quantization. [Protocol approval draft](docs/PROTOCOL_APPROVAL.md) · [GPU execution guide](docs/GPU_EXECUTION_GUIDE.md)

The example command uses the current analysis template. Replace the researcher ID and protocol revision with the real approval, after reviewing the settings.

```sh
uv run --locked hausavision approve configs/confirmatory-bilingual.toml \
  --analysis-plan configs/analysis-plan.toml --researcher "$RESEARCHER_ID" \
  --protocol-revision "$PROTOCOL_REVISION" --decision-record "$AUTHOR_DECISION_RECORD" \
  --pilot-run "$QWEN_PILOT_PREDICTIONS" \
  --qwen-v1-bundle "$QWEN_V1_BUNDLE" --qwen-v1-seal-sha256 "$QWEN_SEAL_SHA256" \
  --pilot-run "$GEMMA_PILOT_PREDICTIONS" \
  --pilot-run "$INTERNVL_PILOT_PREDICTIONS" --output runs/final-approval.json
.venv-pilot-qwen/bin/python -m hausavision run configs/confirmatory-bilingual.toml \
  --model qwen --approval runs/final-approval.json --output runs/final
uv run --locked hausavision analyze runs/final/qwen/predictions.jsonl \
  --confirmatory --output artifacts/final
```

Approval binds the exact configuration, inputs, source code, checkpoint revisions, pilot seals, planned contrasts and analysis plan. Supply remaining checkpoints from their own environments. The analysis records any missing planned checkpoint. Enable formal tests only after a reviewed calibration record. [Experiment progress](docs/EXPERIMENT_PROGRESS.md)

## Notebooks and manuscript

| Notebooks | Work |
| --- | --- |
| 00–03 | Environment, real HaVQA exploration and cleaning, candidate variants and human review |
| 04–06 | Qwen, Gemma, and InternVL inference with saved, resumable predictions |
| 07–11 | Bilingual evaluation, robustness, clustered statistics, human error review, and publication exports |
| 12 | Development smoke or approved full pipeline |
| 13 | Full-checkpoint bilingual development pilots on CUDA |

`paper/main.tex` is an ACL manuscript scaffold. Empirical claims remain pending. See the [manuscript build instructions](docs/execution.md#manuscript-and-tables) and the [historical repository audit](docs/repository-audit.md). The project's [Apache-2.0 license](LICENSE) covers its code. Verify release-specific terms before sharing data, images, or derived annotations.
