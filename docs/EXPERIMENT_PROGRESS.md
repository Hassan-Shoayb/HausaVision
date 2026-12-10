# HausaVision experiment progress

**10 December 2026 · Author-approved preprint released.** The official manuscript repository hosts the verified aggregate results, figures, tables, and reproducibility package. The entries below record what was complete at each earlier milestone. [Publication release v1.0.0](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/releases/tag/v1.0.0) · [Verified results](https://github.com/Hassan-Shoayb/HausaVision-Manuscript/blob/v1.0.0/results/RESULTS_BRIEF.md)

**6 December 2026 · All three development GPU pilots verified locally.** Qwen3.5-4B v1, Gemma 4 E2B v2, and InternVL3.5-4B v2 each returned all 16 planned responses on the same eight validation images. InternVL's run ID and seal match its downloaded receipt. A separate Colab capture has not been supplied. Formal approval, validated evaluation variants, and adjudicated answer judgments remain pending. [Development readiness](DEVELOPMENT_PILOT_READINESS.md) · [Development amendment](PROTOCOL_AMENDMENT_GEMMA_E2B.md)

**6 December 2026 · Development answer review analyzed.** An AI-assisted, researcher-confirmed, unblinded export matched all 48 sealed predictions. All semantic selectors and 46 of 48 language-compliance selectors were filled. Two language selections remain blank despite accompanying notes. The verified export, item-level analysis and figures are stored in the private, Git-ignored research directories. The recorded observations support reviewer calibration. Independent human evaluation remains pending. [Proposed rubric and approval gates](DEVELOPMENT_REVIEW_NEXT_STEPS.md)

**6 December 2026 · Reduced study cohort and variant ledger frozen.** Both authors approved the 602-QA, 253-image cohort and the deterministic draws. The 20 documented development images had zero exact test overlaps. Additional exposure is unknown. The separate 20-image bilingual audit is frozen. Cross-validation accepted 18 orthographic and 18 paraphrase variants on the same 18 images. Four draft-stage exclusions remain unchanged, with reasons undocumented and no replacements. The frozen schedule is 3,720 requests across the three models. [Approval and actions](PROTOCOL_APPROVAL.md) · [GPU notebook](../notebooks/14_gpu_confirmatory_focused.ipynb)

**7 December 2026 · All three production returns verified and frozen.** Each model completed all 1,240 scheduled requests, for 3,720 total. All archives match the independently recorded hashes and approved transfer, checkpoint and plan. The verifier found zero inference errors or empty responses and six baseline truncations at the 48-token limit. The approved 20-image audit produced two private first-pass packets with 120 tasks per author. Performance reporting awaits the two blinded exports and any required consensus.

**8 December 2026 · Author review and final analysis completed.** The two authors submitted 240 review records, approved the exact 22-card consensus export, and separately authorized final analysis. All 3,720 production records replayed from sealed evidence. The primary human audit applies the authors’ documented Task 4 treatment while retaining the submitted label for sensitivity analysis. Paired lexical analysis, human-audit results, tables and figures are verified and stored in the private manuscript preparation package under `artifacts/reduced-v1-analysis/manuscript-preparation/`. The robustness and semantic audit findings remain exploratory. [Approved protocol](PROTOCOL_APPROVAL.md)

## Model and condition completion matrix

The pilot uses eight matched candidate-validation QA items on eight images per model, with one English and one Hausa image prompt for each item. The frozen baseline has 602 QA per condition and model, and the frozen variant ledger contributes 18 slots per variant condition and model. Counts of predictions below refer to genuine pretrained-checkpoint records.

| Model | Condition | Planned slots | Genuine records | Status | Evidence |
| --- | --- | ---: | ---: | --- | --- |
| Qwen3.5-4B | Pilot English with image | 8 | 8 | Pilot-verified | Private returned archive and extraction replay |
| Qwen3.5-4B | Pilot Hausa with image | 8 | 8 | Pilot-verified | Private returned archive and extraction replay |
| Gemma 4 E2B | Pilot English with image | 8 | 8 | Pilot-verified | Private v2 archive, independently recorded seal and extraction replay |
| Gemma 4 E2B | Pilot Hausa with image | 8 | 8 | Pilot-verified | Private v2 archive, independently recorded seal and extraction replay |
| InternVL3.5-4B | Pilot English with image | 8 | 8 | Pilot-verified locally | Private v2 archive, matching receipt and extraction replay |
| InternVL3.5-4B | Pilot Hausa with image | 8 | 8 | Pilot-verified locally | Private v2 archive, matching receipt and extraction replay |
| Qwen3.5-4B | E01 English with image | 602 | 602 | Sealed and verified | Private approved return |
| Qwen3.5-4B | E02 Hausa with image | 602 | 602 | Sealed and verified | Private approved return |
| Qwen3.5-4B | E05 exploratory orthographic variants | 18 | 18 | Sealed and verified | Private approved return |
| Qwen3.5-4B | E06 exploratory paraphrases | 18 | 18 | Sealed and verified | Private approved return |
| Gemma 4 E2B | E01 / E02 / E05 / E06 | 602 / 602 / 18 / 18 | 602 / 602 / 18 / 18 | Sealed and verified | Private approved return |
| InternVL3.5-4B | E01 / E02 / E05 / E06 | 602 / 602 / 18 / 18 | 602 / 602 / 18 / 18 | Sealed and verified | Private approved return |
| All three | Exploratory E01/E02 semantic and language audit | 120 answer tasks across 20 images per author | 120 eligible routed tasks | First passes, signed consensus and primary analysis complete | Private review, release and analysis records |

[Revised GPU pilot config](../configs/gpu-pilot-v2.toml) · [Original GPU pilot config](../configs/gpu-pilot.toml) · [Notebook 13](../notebooks/13_gpu_bilingual_pilot.ipynb) · [Reduced execution configuration](../configs/confirmatory-reduced.toml) · [Original readiness evidence](../artifacts/verification/research_evidence_inventory.json)

## Evidence for each research milestone

| Status | Required evidence | Observed |
| --- | --- | --- |
| Implemented | Real adapters, runnable preflight, raw replay, verification, private review and test coverage | Yes. [Remediation report](REMEDIATION_REPORT.md) |
| Pilot-ready | Plan-only CPU execution, 16 slots per model, official pins, isolated GPU instructions | Yes. Local host lacks CUDA. [GPU guide](GPU_EXECUTION_GUIDE.md) |
| Pilot-verified | Sealed full-checkpoint validation archive, exact plan and extraction replay, usable answers in both languages, and recorded GPU/precision | Qwen v1, Gemma E2B v2, and InternVL v2 completed on Tesla T4 with unquantized FP16. Each had 16 usable outputs. |
| Development answer review | Image-grounded semantic and language observations to calibrate the reviewer rubric | Verified AI-assisted, researcher-confirmed, unblinded export with 48 semantic and 46 compliance selections. The analysis preserved the two missing selections and the original scores. This calibration preceded the separate blinded author audit. [Calibration and approval gates](DEVELOPMENT_REVIEW_NEXT_STEPS.md) |
| Cross-author validation complete | Authorized sampled assignments and four judgments on every eligible draft | The original review exports record 142 choices. Hassan supplied the two missing choices for one paraphrase in a separately archived reply. All 144 judgments are verified, with zero disputes. The draft exclusions and original exports are preserved. [Variant workflow](REDUCED_VARIANT_WORKFLOW.md) |
| Cohort approved | Both private exposure declarations and exact cohort authorization | Declared sources, identity checks, approval provenance and sampling hashes archived. [Protocol approval](PROTOCOL_APPROVAL.md) |
| Authorized inference ready | Successful pilot receipts, eligible cohort, closed variant ledger and both authors' exact inference approval | Complete. The author approvals and transfer verification are retained privately. The production bundle passed fresh staging and exact-plan replay on CPU. |
| Inference completed | Verified terminal records for every approved condition and independently captured completion seals | Qwen, Gemma and InternVL all verified, with 3,720 exact approved requests and extraction replay |
| Scientifically verified | Replayed extraction and matching raw outputs, approved paired denominators and reviewed judgments, reproducible tables and evidence-limited claims | Signed two-author consensus and author-approved analysis completed. The verified tables and figures are available in the private manuscript preparation package. |

The three-model comparison reconciled all 48 records with the same development cohort. Qwen v1 and the Gemma and InternVL v2 seals were replayed with their original checksum-pinned sources. The comparison, telemetry and private reviews remain Git-ignored. The superseded Gemma E4B has no locally supplied raw memory error record. The reduced study reports the two coauthors’ separate blinded first passes and documented consensus, with limited precision for both exploratory components. [Carry-forward procedure](GPU_EXECUTION_GUIDE.md#carry-forward-the-sealed-qwen-v1-pilot)
