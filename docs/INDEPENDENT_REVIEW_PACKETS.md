# Blinded answer review packets

## Reduced-v1 two-author audit

Hassan Shaibu and Jibrin Abdullahi Dallatu each judge the same English and Hausa baseline answers for 20 sampled image–question pairs and all three checkpoints. The maximum is 120 answers and 240 separate first-pass records. Model names, metrics and the other author's judgments are absent from the first-pass HTML. Both authors work separately and archive their original results before discussion. Failed and blank responses stay in the audited coverage counts. The paraphrase and orthography analyses use paired lexical scores under this reduced design.

After the three run seals are independently recorded and locally verified, set `AUTHOR_DECISION_RECORD`, `ANSWER_AUDIT_IDS`, `MANIFEST`, the three `*_FINAL_PREDICTIONS` and the matching three `*_FINAL_SEAL` variables to the exact approved artifacts. From the repository root run the following command.

```sh
umask 077
AUDIT_DIR=data/private-independent-review/reduced-v1
REVIEW=.venv/bin/python
"$REVIEW" tools/review_answers.py prepare --confirmatory --two-author --kind answer \
  --decision "$AUTHOR_DECISION_RECORD" --sample "$ANSWER_AUDIT_IDS" --manifest "$MANIFEST" \
  --predictions "$QWEN_FINAL_PREDICTIONS" "$GEMMA_FINAL_PREDICTIONS" "$INTERNVL_FINAL_PREDICTIONS" \
  --seals "$QWEN_FINAL_SEAL" "$GEMMA_FINAL_SEAL" "$INTERNVL_FINAL_SEAL" \
  --reviewer-a hassan-shaibu --reviewer-b jibrin-abdullahi-dallatu --output-dir "$AUDIT_DIR"
```

Open `reviewer-a.html` for Hassan and `reviewer-b.html` for Jibrin. Choose semantic correctness and language compliance separately. Routine choices need no note. If a numeral, shared name or verbatim scene text gives no diagnostic language evidence, choose **Language-indeterminate** and a reason. Choose **Uncertain** with a short note when an answer cannot be defensibly classified. Save the last complete JSON exports as `hassan-first.json` and `jibrin-first.json`. Keep the private routing key and model outputs closed until those first passes are locked.

```sh
"$REVIEW" tools/review_answers.py consensus-packet --bundle "$AUDIT_DIR" \
  --returns "$AUDIT_DIR/hassan-first.json" "$AUDIT_DIR/jibrin-first.json" \
  --output "$AUDIT_DIR/shared-consensus.html"
```

The shared form appears only when first-pass judgments conflict. Both authors discuss the blinded responses, record a brief joint rationale for reconciled items, and save `shared-consensus.json`. Any unresolved disputed field becomes **Uncertain** and other agreed fields stay intact. Inspect the exact shared file together. Each author separately supplies a private JSON signoff with `schema_version` `1`, their own `author_id` (`hassan-shaibu` or `jibrin-abdullahi-dallatu`), the SHA-256 of the exact shared file as `consensus_sha256`, and `approved` set to `true` only after they agreed. Keep both human signoffs. Compute the digest with `shasum -a 256 "$AUDIT_DIR/shared-consensus.json"`.

```sh
"$REVIEW" tools/review_answers.py consensus-finalize --bundle "$AUDIT_DIR" \
  --returns "$AUDIT_DIR/hassan-first.json" "$AUDIT_DIR/jibrin-first.json" \
  --consensus "$AUDIT_DIR/shared-consensus.json" \
  --signoffs "$AUDIT_DIR/hassan-signoff.json" "$AUDIT_DIR/jibrin-signoff.json" \
  --output "$AUDIT_DIR/two-author-ratings.json"
```

Omit `--consensus` and `--signoffs` if no shared decisions were approved. Keep the resulting dossier in the same directory as the original review bundle. The exploratory audit replays both first-pass records, verifies any joint decisions against both signoffs, and checks every usable answer against its sealed fingerprint. Pre-consensus agreement and the uncertainty and coverage denominators are retained. This procedure uses coauthor consensus and provides no independent third-party adjudication. [Current approval and analysis plan](PROTOCOL_APPROVAL.md)

```sh
"$REVIEW" tools/focused_study.py audit \
  --predictions "$QWEN_FINAL_PREDICTIONS" "$GEMMA_FINAL_PREDICTIONS" "$INTERNVL_FINAL_PREDICTIONS" \
  --seals "$QWEN_FINAL_SEAL" "$GEMMA_FINAL_SEAL" "$INTERNVL_FINAL_SEAL" \
  --answer-audit "$ANSWER_AUDIT_IDS" --decision "$AUTHOR_DECISION_RECORD" \
  --ratings "$AUDIT_DIR/two-author-ratings.json" --output artifacts/reduced-v1-analysis/audit.json \
  --figure-dir artifacts/reduced-v1-analysis/audit-figures
```

## Legacy three-reviewer workflow and development calibration

The sections below describe the prior focused-v1 workflow and its development practice. The companion files remain available for private calibration. Keep reviewer and adjudicator exports private. Do not distribute the private task key, model identities, automatic scores, the researcher's previous notes, or other reviewers' choices to first-pass reviewers.

## People and practice

Hassan Shaibu can coordinate assignments, collect consent and retain the pseudonym roster and private key. Jibrin Abdullahi Dallatu and one additional qualified Hausa–English speaker can serve as first-pass reviewers after confirming their roles and independence. Recruit a distinct adjudicator. A variant drafter is ineligible to review or adjudicate that variant lineage. A coordinator should serve as an independent reviewer only when eligible for the exact work and able to remain blinded. Keep the role and consent confirmations in a private record.

Two blank development answer-review packets are ready under `data/reviewer-calibration/answers-v2/` as `reviewer-a.html` and `reviewer-b.html`. They cover 48 sealed answers from eight validation images and require no network connection. Select a short common block for initial practice and measure the time. Any review of this development cohort is calibration evidence. The existing AI-assisted annotations are separate. The variant practice packet `data/annotation-pilot/draft-streamlined-v1.html` contains the existing 24 blank tasks across 12 validation images. It preserves the underlying validation plan and original draft packet. [Variant stages and import commands](HUMAN_ANNOTATION_GUIDE.md#collect-and-import-each-stage)

1. Each reviewer opens only their assigned HTML and makes selections directly from the image and question. They work independently, with no AI assistance in the first pass. Do not use the prior researcher observations as an answer key.
2. For a single answer, mark semantic correctness and requested-language compliance separately. A bare numeral, shared name, or exact scene transcription without diagnostic wording can be semantically correct while language-indeterminate. Select the reason category. A genuine ambiguity uses **Uncertain** and a short note. For a pair, assess whether the two answers convey the same claim. Equivalent answers can both be incorrect. Select **Uninterpretable** where either answer cannot be interpreted and briefly explain why.
3. Leave routine comments blank. Add a sentence for uncertain, unparsable, or exceptional cases. Use the previous and next buttons to move between assignments. Download during breaks. Reopen the same packet and select the saved JSON to continue, retaining the existing export. Finish all assignments before submitting the final cumulative JSON.
4. The coordinator keeps both first-pass returns unedited. The adjudicator receives a separate blinded HTML showing the source, the responses, both locked first-pass decisions and their notes only for disputes. They record a final decision and short reason for each case. The join preserves both original judgments, the adjudicator’s determination and the stable task and answer fingerprints. Routine matching first-pass choices flow through automatically. Retained uncertainty stays distinct from missing selections.

Useful calibration questions include whether a spelling change preserves the intended Hausa lexical item, whether a fractional count depends on units or pieces, whether an echo supplies an answer, and when a literal word on a sign supplies enough requested-language evidence. Have reviewers decide practice items independently first. Discuss differences after the independent practice decisions are locked. Use the figures from the earlier review to identify themes, keeping documented study decisions prospective. [Proposed scoring rules](DEVELOPMENT_REVIEW_NEXT_STEPS.md)

## Coordinator commands after author approval and verified runs

Run from the repository root. The placeholders identify private paths. Replace `DECISION` with the exact agreed author decision JSON passed to `hausavision approve`. Its `answer_audit_sha256` must match the predetermined `answer-audit-qa-ids.json`. That file contains distinct integer QA IDs sampled before generation. The tool requires the seal-verified, approved run for each of the three models and checks the manifest SHA-256 before loading images. It selects both baseline languages for each fixed audit item. The separate `pair` bundle has no sample file and covers all valid Hausa base–paraphrase pairs with two usable answers. Failed and empty records stay in the review coverage ledger.

```sh
umask 077
REVIEW_ROOT=data/private-independent-review
DECISION=data/decisions/author-decision.json
AUDIT=data/decisions/answer-audit-qa-ids.json
MANIFEST=/absolute/path/to/approved/candidate_image_disjoint.jsonl
QWEN=/absolute/path/to/sealed/qwen/predictions.jsonl
GEMMA=/absolute/path/to/sealed/gemma/predictions.jsonl
INTERNVL=/absolute/path/to/sealed/internvl/predictions.jsonl
review() { uv run --locked python tools/review_answers.py "$@"; }

review prepare --confirmatory --kind answer --decision "$DECISION" \
  --sample "$AUDIT" --manifest "$MANIFEST" --predictions "$QWEN" "$GEMMA" "$INTERNVL" \
  --seals "$QWEN_FINAL_SEAL" "$GEMMA_FINAL_SEAL" "$INTERNVL_FINAL_SEAL" \
  --reviewer-a reviewer-a --reviewer-b reviewer-b --output-dir "$REVIEW_ROOT/answers"
review prepare --confirmatory --kind pair --decision "$DECISION" \
  --manifest "$MANIFEST" --predictions "$QWEN" "$GEMMA" "$INTERNVL" \
  --seals "$QWEN_FINAL_SEAL" "$GEMMA_FINAL_SEAL" "$INTERNVL_FINAL_SEAL" \
  --reviewer-a reviewer-a --reviewer-b reviewer-b --output-dir "$REVIEW_ROOT/paraphrases"
```

Send only each `reviewer-a.html` or `reviewer-b.html` to its assigned actor. When both returns for one bundle are complete, point `BUNDLE` at that directory and set the respective incoming paths. The review program reports the exact remaining count for a partial return and rejects copies from a different packet. Keep a copy of each original return, the custody JSON and the source packet. Run the same commands for the other bundle with separate paths.

```sh
BUNDLE="$REVIEW_ROOT/answers"
RETURN_A="$BUNDLE/returned-reviewer-a.json"
RETURN_B="$BUNDLE/returned-reviewer-b.json"

review adjudicate --bundle "$BUNDLE" --returns "$RETURN_A" "$RETURN_B" \
  --adjudicator adjudicator-c --output "$BUNDLE/adjudicator.html"

review finalize --bundle "$BUNDLE" --returns "$RETURN_A" "$RETURN_B" \
  --adjudicator adjudicator-c --adjudicated "$BUNDLE/returned-adjudicator.json" \
  --output "$BUNDLE/joined-ratings.jsonl"
```

If the first command reports zero disputes, omit `--adjudicated` from the second. Use the joined answer JSONL for `--ratings` and the joined paraphrase JSONL for `--pair-ratings` in the existing evaluator. Preserve each bundle’s `custody.json`, which includes reviewable and unavailable counts, packet fingerprints, the seed and input seal SHA-256 values. Keep `joined-ratings.agreement.json` with the two first-pass returns. It records raw agreement and Cohen’s kappa on the original dispositions before adjudication. Degenerate kappa is reported as undefined. The sidecar fields `dispositions`, `reason_code`, and `notes` preserve the distinction between language-indeterminate, uncertain and missing while the existing Boolean/null scorer continues to work. [Existing scoring CLI](../src/hausavision/cli.py)
