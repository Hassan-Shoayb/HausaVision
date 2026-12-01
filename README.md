# HausaVision

HausaVision evaluates bilingual Hausa and English visual question answering on HaVQA. Its executable research pipeline prepares image-disjoint candidate manifests, runs three pinned multimodal checkpoints, manages reviewed Hausa question variants, and produces paired evaluation reports and publication figures.

The pinned release contains 6,020 QA records. The default prepared snapshot contains 4,812/602/602 usable official train/validation/test rows and 4,779/437/602 candidate image-disjoint rows. Mixed publisher splits are available for exploratory comparison. The candidate status is deliberate. The researcher must resolve near duplicates and prior exposure before freezing a holdout. [Dataset verification](docs/dataset-verification.md)

## Start on CPU

Use Python 3.11–3.13 and uv. Run these commands from the checkout.

```sh
uv sync --locked --python 3.12
uv run --locked hausavision doctor
uv run --locked hausavision download data/shards
uv run --locked hausavision prepare data/shards data/prepared
uv run --locked hausavision plan configs/development.toml
uv run --locked python -m pytest -q
uv run --locked python tools/check_notebooks.py
```

If `data/prepared` already exists, reuse it for planning. Preparation writes a fresh immutable snapshot and accepts `--exposed-images path/to/image_ids.txt` for known prior development exposure. The datasource and full checkpoint caches stay outside version control.

## Run model development checks

Use separate environments for Qwen/Gemma and InternVL. Install a supported PyTorch/torchvision pair for the local accelerator first when the default package wheels do not match it.

```sh
uv venv --python 3.12 .venv-qg
uv pip install --python .venv-qg/bin/python -e . -r requirements/qwen.txt -r requirements/gemma.txt
uv venv --python 3.12 .venv-internvl
uv pip install --python .venv-internvl/bin/python -e . -r requirements/internvl.txt

.venv-qg/bin/python -m hausavision doctor
.venv-qg/bin/python -m hausavision run configs/development.toml --model qwen --output runs/development
.venv-qg/bin/python -m hausavision run configs/development.toml --model gemma --output runs/development
.venv-internvl/bin/python -m hausavision run configs/development.toml --model internvl --output runs/development
```

Repeat an identical command to resume it. Each model directory contains a frozen `run.json`, resolved hardware in `execution.json`, incremental `predictions.jsonl`, and load or failure events. Use a new output directory when changing the configuration. A model load failure leaves the cohort incomplete. Terminal inference errors remain in the prediction log and operational scoring denominator. Exact data-integrity errors halt confirmatory runs.

[Execution and reproducibility guide](docs/execution.md) · [Model integration audit](docs/model-verification.md)

## Score and report

Use real saved prediction logs. The following example uses a completed Qwen development run.

```sh
uv run --locked hausavision evaluate runs/development/qwen/predictions.jsonl --output artifacts/development
uv run --locked hausavision analyze runs/development/qwen/predictions.jsonl --output artifacts/development
uv run --locked hausavision figures runs/development/qwen/predictions.jsonl \
  --dataset-manifest data/prepared/candidate_image_disjoint.jsonl --output artifacts/development
```

The evaluator exports CSV and the figure pipeline exports PDF, SVG, PNG, CSV, and LaTeX. Supply additional completed prediction logs for model comparisons. Human semantic correctness, answer-language compliance, paraphrase equivalence, and error labels require separate reviewed judgments. The workflow in notebooks 03 and 07–11 keeps these distinct from automatic lexical scores.

## Freeze a final experiment

`configs/confirmatory-bilingual.toml` covers the English and Hausa baseline. `configs/confirmatory.toml` also requires the versioned human-review ledger at `data/annotations/ledger.json`. Inspect the prepared manifest and preregister the estimands, analysis settings, and any previous exposure before producing final predictions. [Candidate research protocol](docs/research-protocol.md)

The example command uses the current analysis template. Replace the researcher ID and protocol revision with the real approval, after reviewing the settings.

```sh
uv run --locked hausavision approve configs/confirmatory-bilingual.toml \
  --analysis-plan configs/analysis-plan.toml --researcher "$RESEARCHER_ID" \
  --protocol-revision "$PROTOCOL_REVISION" --output runs/final-approval.json
.venv-qg/bin/python -m hausavision run configs/confirmatory-bilingual.toml \
  --model qwen --approval runs/final-approval.json --output runs/final
uv run --locked hausavision analyze runs/final/qwen/predictions.jsonl \
  --confirmatory --output artifacts/final
```

Approval binds the exact configuration, inputs, source code, checkpoint revisions and analysis plan. Supply remaining checkpoints from their own environments. A missing planned checkpoint is visible in the analysis and its planned hypotheses remain in the testing family when testing was approved.

## Notebooks and manuscript

| Notebooks | Work |
| --- | --- |
| 00–03 | Environment, real HaVQA exploration and cleaning, candidate variants and human review |
| 04–06 | Qwen, Gemma, and InternVL inference with saved, resumable predictions |
| 07–11 | Bilingual evaluation, robustness, clustered statistics, human error review, and publication exports |
| 12 | Development smoke or approved full pipeline |

`paper/main.tex` is an ACL manuscript scaffold. Empirical claims remain pending. See the [manuscript build instructions](docs/execution.md#manuscript-and-tables) and the [historical repository audit](docs/repository-audit.md). The project's [Apache-2.0 license](LICENSE) covers its code. Verify release-specific terms before sharing data, images, or derived annotations.
