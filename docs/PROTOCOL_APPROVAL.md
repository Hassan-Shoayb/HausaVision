# HausaVision reduced study approval and execution

**`reduced-v1` · 6 December 2026.** The exact cohort is approved and frozen, the deterministic draws are authorized, and cross-author validation is complete. The frozen variant ledger and both author approval references are bound to the verified private production bundle. The three sealed development runs and earlier observations retain their original provenance. [Experiment progress](EXPERIMENT_PROGRESS.md)

## Fixed scope

| Component | Planned work and analysis |
| --- | --- |
| Bilingual baseline | E01 English questions/answers and E02 Hausa questions/answers for every eligible paired QA, same image. Report normalized exact match, raw exact match and token F1, with signed paired English-minus-Hausa effects and image-clustered 95% intervals when estimable. |
| Exploratory robustness | Draw 20 distinct eligible images and one QA per image. Assign one E05 orthographic and one E06 paraphrase per QA, so each family separately has up to 20 distinct images and the families share the drawn source cohort. Compare each accepted variant with its original E02 answer, using the same image and reference. Report lexical transitions and paired effects, with image-clustered 95% intervals when estimable. A rejected or uncertain variant receives no inference slot. |
| Exploratory semantic and language audit | Independently draw 20 bilingual image–QA pairs before inference. Audit both baseline languages for all three models. Compare exact metrics and token overlap against determinate semantic choices. Report two-author first-pass agreement, the consensus outcomes, uncertain or missing counts, and language-indeterminate counts. Use conditional rates with 95% Wilson intervals and coverage. No separate human output-equivalence task for paraphrases. |

Retain [the three pinned checkpoints](model-verification.md) Qwen3.5-4B, Gemma 4 E2B IT, and InternVL3.5-4B Instruct. Keep pilot-tested unquantized CUDA FP16, batch one, greedy decoding, 48 new tokens, native image input, and replayable extraction. Keep original single-reference lexical rules. In semantic review, visually supported synonyms, exact numeric equivalents with compatible units, and harmless elaboration can receive credit. Code bare numerals, shared names and verbatim scene text without diagnostic wording as language-indeterminate. Terminal failures and empty answers count as zero for operational lexical scores. Retain them in audit coverage and never ask reviewers to score an unavailable response. [Scoring context](DEVELOPMENT_REVIEW_NEXT_STEPS.md) · [Pinned analysis settings](../configs/analysis-plan.toml)

The robustness and audit subsets are **exploratory and low precision**. At 20 determinate independent images the worst-case pointwise Wilson half-width for a binary rate is about **20 percentage points**. Fewer eligible or determinate images further widen it. Keep the paired image-bootstrap settings at 5,000 draws, seed 42 and the existing minimum 20 effective groups. Report counts, effects, coverage and availability bounds when a paired interval is unavailable or degenerate. Do not report significance or equivalence, or claim the audit generalizes to all questions. HaVQA’s Hausa questions are translated, and language contrasts also combine reference and output-language effects. [Wilson interval formula](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) · [HaVQA dataset paper](https://aclanthology.org/2023.findings-acl.646/)

## 1. Sign the cohort before opening examples

The dated declarations and their source are recorded privately. Hassan’s eight model-pilot images and Jibrin’s 12 annotation-pilot images are distinct validation images. None intersects official or candidate test at exact image identity. Both authors report additional exposure as unknown. Repository records show all-split aggregate inspection. The existing official test plan does not establish item-level author use.

The approved cohort is **602 QA pairs across 253 images**, with **zero exclusions based on the documented development images**. The candidate manifest SHA-256, original approval reply and author declarations are bound to the private local `runs/approved/reduced-cohort-decision.json` record.

The existing preparation metadata lists 602 test QA and no recorded prior-development exclusions. The original validation and test splits share 63 exact images affecting 82 test QA. Recorded exclusions and actual exposure are distinct. Exclude identified exposed groups and known exposed near-duplicates. If official validation was used and individual exposure cannot be isolated, exclude the affected overlapping groups conservatively. Obtain author authorization for any required new preparation and re-record the resulting manifest and provenance hashes before sampling. Keep candidate files private and check release permissions before sharing. [Dataset verification](dataset-verification.md)

The authorized prepared directory has been staged at `data/exploratory-reduced/`. The sampler ran once from the repository root and locked the assignments and audit draw. Keep the original preparation and use the existing receipt for this run.

```sh
umask 077
.venv/bin/python tools/focused_study.py sample \
  --manifest data/exploratory-reduced/candidate_image_disjoint.jsonl \
  --decision runs/approved/reduced-cohort-decision.json \
  --output runs/approved/reduced-sample
```

## 2. Complete cross-author variant validation

When both exact-cohort approvals explicitly authorize the deterministic draft assignments, bind that authorization and the generated assignment hash in `runs/approved/reduced-annotation-decision.json`. Otherwise, obtain both authors’ assignment approval first. Hassan and Jibrin each draft ten E05 and ten E06 items, then check only the other author's drafts for meaning, naturalness, answerability, and answer preservation. Model outputs stay out of this stage. Preserve both views and a short rationale when a disagreement is resolved. Keep unresolved items uncertain and exclude them from the variant run. This is **cross-author validation by two coauthors**. [Variant packet commands](REDUCED_VARIANT_WORKFLOW.md)

## 3. Sign the exact workload and run Notebook 14

After the variant tool closes the ledger at `data/exploratory-reduced/ledger.json`, generate the unsigned exact inference record. Both authors approve the checksums, realized counts and exclusions, then execute the machine approval and bundle commands. Run Notebook 14 in a separate compatible CUDA session for **Qwen, Gemma and InternVL**. Keep each private archive, receipt and independently recorded seal. [Copy-ready commands, notebook gates and return imports](GPU_EXECUTION_GUIDE.md#final-execution-after-author-approval)

The draft-stage exclusions remove both variant assignments for two images without replacement. Original dispositions remain two rejected and two uncertain, with reasons undocumented. Cross-validation accepted **18 orthographic and 18 paraphrase variants across the same 18 images**. The 602 eligible baseline QA and those 36 variants schedule **1,240 requests per model and 3,720 total**. The exact formula is `3 × (2N + O + P)`. All 144 variant judgments are complete, including two separately recorded supplemental choices. No items required consensus. The planned blinded audit includes up to 240 output-review records with 480 semantic/language selections. Pilot-based adapter time is about **2.1 GPU hours** total. Allow **4–6 GPU-session hours** depending on cold checkpoint downloads, queueing, or recovery. [Pilot telemetry and model constraints](DEVELOPMENT_PILOT_READINESS.md)

## 4. Blind the audit and verify all results

After importing all three genuine runs, generate the baseline audit packets from the preselected 20 QA IDs. Each author locks separate choices with model identity, automatic scores and the other author's answers hidden. The two frozen draws share two images, so the authors may recognize those images from variant work. Resolve disagreements jointly with separate sign-offs and a short rationale. If either reviewer remains unsure, preserve that dimension as uncertain. Report the two locked first passes and the effect of excluding unresolved cases. Drafting the manuscript follows the verified lexical and semantic tables, figures, and coverage checks. [Two-author audit, scoring and figure commands](INDEPENDENT_REVIEW_PACKETS.md)
