# HausaVision

**Beyond English: A Cross-Lingual Evaluation of Multimodal Large Language Models for Hausa Visual Question Answering**

[**Read the final preprint (PDF)**](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/releases/download/v1.0.0/HausaVision-Manuscript.pdf) · [Official manuscript repository](https://github.com/Hassan-Shoayb/HausaVision-Manuscript) · [Publication release v1.0.0](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/releases/tag/v1.0.0)

| Author | Affiliation | ORCID |
| --- | --- | --- |
| Shaibu Hassan | Yobe State Information Technology Development Agency (YITDA), Center for Artificial Intelligence & Robotics (CAIR), Damaturu, Nigeria | [0009-0004-8283-462X](https://orcid.org/0009-0004-8283-462X) |
| Jibrin Abdullahi Dallatu | Faculty of Artificial Intelligence Technologies, ITMO University, Saint Petersburg, Russia | [0009-0000-0084-5140](https://orcid.org/0009-0000-0084-5140) |

## Research Publication

The author-approved research preprint is publicly available in the [official publication repository](https://github.com/Hassan-Shoayb/HausaVision-Manuscript). Its [v1.0.0 release](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/releases/tag/v1.0.0) contains the final PDF and a downloadable package with the LaTeX source, bibliography, figures, tables, aggregate results, and verification records. HausaVision is the companion repository for the research implementation, experiments, and development history.

## Research overview

Visual question answering requires a model to interpret an image and answer a question in the requested language. Hausa has limited coverage in multimodal benchmarks, which makes evaluation in Hausa important for understanding how results from English carry over to other languages. Even when a model gives a correct answer, a single reference can make the score sensitive to wording and punctuation.

HausaVision compares English and Hausa under matched visual conditions. It audits the released benchmark for exact image overlap, evaluates three pinned checkpoints, explores orthographic and paraphrase variations, and compares lexical scores with blinded author judgments. The post-hoc rescoring examines how much terminal punctuation changes the lexical results.

## Methodology

- **Dataset and integrity.** The study used the pinned HaVQA release, with paired English and Hausa questions and one reference answer per language. It verified the dataset shards and hashed decoded image content. The official validation and test splits shared 63 exact images, affecting 82 test rows. There was no exact image overlap between the official training and test splits. The prepared image-disjoint cohort retained all 602 test question pairs across 253 images. [Dataset audit](docs/dataset-verification.md)
- **Models and experiment.** Qwen3.5-4B, Gemma 4 E2B IT, and InternVL3.5-4B Instruct ran zero-shot with their native image preprocessing and chat templates. The English and Hausa conditions use the same image and question identity. Question language, requested answer language, and reference language change together. Both conditions use an English task instruction. Production used unquantized FP16 on Tesla T4, batch size one, disabled sampling, and a 48-new-token cap. All 3,720 scheduled requests yielded scorable answers, including six that reached the cap. [Reduced-v1 configuration](configs/confirmatory-reduced.toml) · [Pinned checkpoints and recorded execution environment](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/blob/v1.0.0/results/production-execution-aggregate.json)
- **Evaluation and statistics.** The frozen baseline reports strict exact match, normalized exact match (NEM), and mean token F1. Bilingual NEM differences use 5,000 paired image-cluster bootstrap draws and pointwise 95% intervals. Two authors separately judged 120 responses on 20 sampled images with model identities, automatic scores, reference answers, and the other author’s judgments hidden. Consensus resolved disagreements. The audit reports semantic correctness and requested-language compliance separately, with Wilson intervals for determinate rates within model–language groups. [Approved protocol](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/blob/v1.0.0/methodology/APPROVED_PROTOCOL.md) · [Statistical methods](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/blob/v1.0.0/methodology/STATISTICAL_METHODS.md)

## Verified findings

### Frozen bilingual baseline

Each model has 602 question pairs. NEM gaps are English minus Hausa in percentage points with pointwise 95% intervals. Token F1 is on a 0–100 scale.

| Model | English NEM | Hausa NEM | NEM gap (95% interval) | Token F1, English / Hausa |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 2.16% | 0.66% | +1.50 (0.48 to 2.72) | 10.39 / 3.93 |
| Gemma 4 E2B IT | 1.33% | 0.50% | +0.83 (−0.17 to 1.94) | 12.13 / 4.97 |
| InternVL3.5-4B Instruct | 3.99% | 0.00% | +3.99 (2.56 to 5.56) | 15.76 / 0.42 |

### Exploratory and post-hoc findings

- **Exploratory human audit.** The authors judged 50/55 determinate English answers and 8/58 determinate Hausa answers semantically correct. Strict exact match credited 4 of those 58 answers. These counts describe the audited sample.
- **Exploratory Hausa variants.** The orthographic and paraphrase comparisons used the same 18 images. Near-zero exact-match scores and the small sample left robustness unresolved.
- **Post-hoc punctuation sensitivity.** Removing one eligible terminal punctuation mark raised English NEM to 22–37% and recovered 13 additional matches among the semantically correct answers. Forty-one remained unmatched, with causes unclassified. [Verified results and source tables](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/blob/v1.0.0/results/RESULTS_BRIEF.md)

## Repository structure

| Path | Purpose |
| --- | --- |
| [`src/hausavision/`](src/hausavision/) | Dataset preparation, inference and resume support, answer extraction, evaluation, and clustered statistics |
| [`configs/`](configs/) and [`requirements/`](requirements/) | Study configurations and isolated checkpoint dependencies |
| [`notebooks/`](notebooks/) | Walkthroughs from setup through evaluation, plus the hosted GPU notebooks for development and approved production |
| [`tools/`](tools/) and [`tests/`](tests/) | Dataset auditing, transfer and review utilities, notebook checks, and CPU tests with synthetic inputs |
| [`docs/`](docs/) | Protocol, environment setup, dataset and model audits, and research milestones |
| [`paper/`](paper/) | Historical ACL scaffold preserved for project provenance |

## Installation and reproducibility

Use Python 3.11–3.13 and `uv`. The CI environment uses Python 3.12. The lockfile installs the core package and CPU validation tools. These checks require no model weights or dataset download.

```sh
git clone https://github.com/Hassan-Shoayb/HausaVision.git
cd HausaVision
uv sync --locked --python 3.12
uv run --locked hausavision doctor
uv run --locked python -m pytest -q
uv run --locked python tools/check_notebooks.py
```

To independently check the distributed aggregate tables, approved configuration hashes, and public artifacts, use the standard-library verifier in the tagged publication package.

```sh
git clone --branch v1.0.0 --depth 1 https://github.com/Hassan-Shoayb/HausaVision-Manuscript.git
cd HausaVision-Manuscript
python3 -B reproducibility/verify_results.py
```

Full inference and record-level replay require authorized HaVQA inputs, the approved manifests and review records, pinned checkpoints and an appropriate GPU environment. The runner records execution metadata, saves incremental predictions, resumes a matching run, and seals final journals for verification. Model environments are installed separately. [Execution and reproducibility](docs/execution.md) · [GPU execution guide](docs/GPU_EXECUTION_GUIDE.md) · [Experiment progress](docs/EXPERIMENT_PROGRESS.md)

## Limitations, ethics, and licensing

The bilingual contrast measures the task conditions together. It cannot isolate comprehension, answer generation, or visual grounding. Exact hashes leave near-duplicates and foundation-model pretraining exposure unresolved. The human audit uses a 20-image sample and two author-raters. Single references and translated questions limit what can be inferred about Hausa VQA in other settings. The approved disclosure records AI assistance in variant drafting, software and manuscript preparation, and one audit consultation with an associated sensitivity analysis. [Methods and limitations](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/blob/v1.0.0/methodology/METHODS_AND_LIMITATIONS.md) · [AI-assistance disclosure](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/blob/v1.0.0/ethics/AI_ASSISTANCE_DISCLOSURE.md)

The research software uses Apache-2.0. The author-owned manuscript is All Rights Reserved. Original HaVQA materials, model weights, and other third-party assets have their own terms. The public release uses aggregates and excludes original images and QA excerpts, case-level predictions, and private reviewer records. [Software license](LICENSE) · [Publication licensing](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/blob/v1.0.0/LICENSE) · [Data availability](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/blob/v1.0.0/DATA_AVAILABILITY.md)

## Citation

Use the approved preprint byline and title. Machine-readable metadata is available in [CITATION.cff](CITATION.cff).

```bibtex
@unpublished{hassan-dallatu-2026-hausavision,
  author = {Hassan, Shaibu and {Jibrin Abdullahi Dallatu}},
  title  = {Beyond English: A Cross-Lingual Evaluation of Multimodal Large Language Models for Hausa Visual Question Answering},
  note   = {Author-approved preprint},
  year   = {2026},
  url    = {https://github.com/Hassan-Shoayb/HausaVision-Manuscript/releases/tag/v1.0.0}
}
```
