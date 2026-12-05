# HausaVision experiment progress

**5 December 2026 · Development GPU execution in progress.** The Qwen3.5-4B development archive contains all 16 planned responses across eight validation images and passed technical verification. Gemma 4 E2B replaces E4B after the researcher-reported memory limit. E2B and InternVL still await their GPU pilots. Formal approval, validated test variants, and adjudicated answer judgments remain pending. [Development amendment](PROTOCOL_AMENDMENT_GEMMA_E2B.md)

## Model and condition completion matrix

The pilot uses eight matched candidate-validation QA items on eight images per model, with one English and one Hausa image prompt for each item. Candidate final baseline counts are 602 per condition and model and may change after author exposure review. Variant counts are unknown until independent annotation and a frozen cohort. Counts of predictions below refer to genuine pretrained-checkpoint records.

| Model | Condition | Planned slots | Genuine records | Status | Evidence |
| --- | --- | ---: | ---: | --- | --- |
| Qwen3.5-4B | Pilot English with image | 8 | 8 | Pilot-verified | Private returned archive and extraction replay |
| Qwen3.5-4B | Pilot Hausa with image | 8 | 8 | Pilot-verified | Private returned archive and extraction replay |
| Gemma 4 E2B | Pilot English with image | 8 | 0 | Pilot-ready | Versioned Notebook 13 plan |
| Gemma 4 E2B | Pilot Hausa with image | 8 | 0 | Pilot-ready | Versioned Notebook 13 plan |
| InternVL3.5-4B | Pilot English with image | 8 | 0 | Pilot-ready | Notebook 13 plan |
| InternVL3.5-4B | Pilot Hausa with image | 8 | 0 | Pilot-ready | Notebook 13 plan |
| Qwen3.5-4B | E01 English with image | 602 candidate | 0 | Awaiting pilots and protocol approval | Bilingual candidate plan |
| Qwen3.5-4B | E02 Hausa with image | 602 candidate | 0 | Awaiting pilots and protocol approval | Bilingual candidate plan |
| Gemma 4 E2B | E01 English with image | 602 candidate | 0 | Awaiting pilots and protocol approval | Bilingual candidate plan |
| Gemma 4 E2B | E02 Hausa with image | 602 candidate | 0 | Awaiting pilots and protocol approval | Bilingual candidate plan |
| InternVL3.5-4B | E01 English with image | 602 candidate | 0 | Awaiting pilots and protocol approval | Bilingual candidate plan |
| InternVL3.5-4B | E02 Hausa with image | 602 candidate | 0 | Awaiting pilots and protocol approval | Bilingual candidate plan |
| Qwen3.5-4B | E05 orthographic variants | Unknown | 0 | Awaiting human annotation and protocol approval | Confirmatory variant ledger missing |
| Qwen3.5-4B | E06 paraphrases | Unknown | 0 | Awaiting human annotation and protocol approval | Confirmatory variant ledger missing |
| Gemma 4 E2B | E05 orthographic variants | Unknown | 0 | Awaiting human annotation and protocol approval | Confirmatory variant ledger missing |
| Gemma 4 E2B | E06 paraphrases | Unknown | 0 | Awaiting human annotation and protocol approval | Confirmatory variant ledger missing |
| InternVL3.5-4B | E05 orthographic variants | Unknown | 0 | Awaiting human annotation and protocol approval | Confirmatory variant ledger missing |
| InternVL3.5-4B | E06 paraphrases | Unknown | 0 | Awaiting human annotation and protocol approval | Confirmatory variant ledger missing |
| All three | Optional language and modality diagnostics | Scope to be agreed | 0 | Implemented where configured; exploratory | Registry, not in pilot or approval |

[Revised GPU pilot config](../configs/gpu-pilot-v2.toml) · [Original GPU pilot config](../configs/gpu-pilot.toml) · [Notebook 13](../notebooks/13_gpu_bilingual_pilot.ipynb) · [Bilingual draft](../configs/confirmatory-bilingual.toml) · [Robustness draft](../configs/confirmatory.toml) · [Original readiness evidence](../artifacts/verification/research_evidence_inventory.json)

## What unlocks each remaining status

| Status | Required evidence | Observed |
| --- | --- | --- |
| Implemented | Real adapters, runnable preflight, raw replay, verification, private review and test coverage | Yes. [Remediation report](REMEDIATION_REPORT.md) |
| Pilot-ready | Plan-only CPU execution, 16 slots per model, official pins, isolated GPU instructions | Yes. Local host lacks CUDA. [GPU guide](GPU_EXECUTION_GUIDE.md) |
| Pilot-verified | Sealed full-checkpoint validation archive, exact plan and extraction replay, usable answers in both languages, and recorded GPU/precision | Qwen v1 passed on Tesla T4 with FP16. All 16 outputs were usable. Gemma E2B and InternVL are pending. |
| Development answer review | Qualified review of image-grounded meaning, requested language, and potential reference or translation issues | Qwen review priorities are documented privately. Independent human judgments are pending. |
| Awaiting human annotation | Private validation workbench plus empty pending tasks | 24 pending draft assignments across 12 real validation images, zero submissions or approvals. [Annotation guide](HUMAN_ANNOTATION_GUIDE.md) |
| Awaiting protocol approval | Author exposure and scientific decisions, actual development receipts and manuscript endpoint scope | Draft provided, no author approval. [Protocol approval](PROTOCOL_APPROVAL.md) |
| Confirmatory-ready | Successful pilot receipts, vetted holdout and decision record, scoped approved variant ledger where applicable, explicit tested dtype and signed-off analysis plan | No |
| Confirmatory-completed | Verified complete run logs for every selected model with terminal status per planned condition and an independently captured seal | No |
| Scientifically verified | Replayed extraction and matching raw outputs, approved paired denominators and reviewed judgments, reproducible tables and evidence-limited claims | No |

The Qwen archive, original seal and original scores stay in the private returned-pilot directory. A CPU comparison revalidated the v1 archive against the revised cohort, accepted all 16 Qwen records as a carry-forward, and marked E2B and InternVL as pending. Superseded Gemma E4B has no locally supplied raw memory error record. The confirmatory counts above remain zero. Confirmatory findings still need an approved protocol, final runs, human review, and statistical analysis. [Carry-forward procedure](GPU_EXECUTION_GUIDE.md#carry-forward-the-sealed-qwen-v1-pilot)
