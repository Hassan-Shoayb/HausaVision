# HaVQA human annotation guide

For the current reduced-v1 study, use the [two-author variant packets](REDUCED_VARIANT_WORKFLOW.md) and [blinded answer audit](INDEPENDENT_REVIEW_PACKETS.md#reduced-v1-two-author-audit). The workflow below preserves the development pilot and earlier study design.

The development pilot prepares Hausa question variants on 12 distinct images from the image-disjoint candidate validation split. It supports a future HaVQA-Robust study and is for piloting the task design, instructions, and acceptance criteria. Keep this cohort out of any confirmatory test-variant export. Review model answers under the separate blinded workflow in notebook 10. [Research protocol](research-protocol.md)

## Roles and access

| Role | Responsibility |
| --- | --- |
| Research coordinator | Freeze the plan, assign pseudonymous IDs, confirm consent and qualifications, retain unedited submissions, and distribute distinct packet stages. Hassan Shaibu is a proposed coordinator and may serve as an independent reviewer on items he did not draft or adjudicate, subject to actual participation and eligibility. |
| Drafter | Propose an original Hausa variant from the source question, answer, and image, or record an inapplicability reason. A drafter cannot review or adjudicate that candidate lineage. |
| Two independent reviewers | Review each exact candidate revision separately. Jibrin Abdullahi Dallatu is a proposed Hausa reviewer, subject to consent, relevant proficiency, capacity, and actual completion. The other reviewer must be a different eligible person and may be Hassan if the conditions above hold. |
| Adjudicator | Resolve the two independent judgments, record the rationale, and approve or reject the exact revision. This must be a third evaluator who did not draft, review, or otherwise take a conflicting role in the lineage. |

Confirm the actual division of labor before collecting data. If staffing provides only two people, the workflow can collect drafts or partial reviews. Approval requires all roles to be filled with independent participants. Log contributions for the manuscript after work is performed and confirmed. Keep the private link between names and pseudonymous IDs outside packets. Retain original response JSONs, immutable state snapshots, and access-controlled backups. Confirm the applicable license and sharing terms for HaVQA text and images before sending any files. [HaVQA release verification](dataset-verification.md)

## What to draft and review

| Assignment | Drafting rule |
| --- | --- |
| Paraphrase | Change the wording or grammatical construction naturally in Hausa. Preserve the image referent, time, count, polarity, presuppositions, scope, and the expected answer. Keep the question in Hausa and avoid hints about the answer. |
| Orthographic variation | Apply a plausible written convention or word-boundary change while preserving the intended words and scope. Explain the convention and any regional restriction. |
| Hooked-letter variation | Isolate a change involving `ɓ`, `ɗ`, `ƙ`, or `ƴ`, with the rest of the wording held fixed. The letter change must work in context without creating a competing interpretation. Record which letter(s) changed and why the question remains clear. |

Use the exact source image and the supplied Hausa question and answer. Check that the source itself is answerable and that the answer fits. A source defect, insufficient imagery, plausible change in word identity, or an artificial spelling can make the item unsuitable. Use **Skip** and describe why. A casing, terminal-punctuation, or repeated-whitespace change alone does not meet the pilot definition. Copying the English source or duplicating a different candidate for the same QA is rejected at import. The hook check enforces a controlled spelling change, while a Hausa speaker must still determine meaning and acceptability. The pilot script never generates linguistic alternatives.

Each reviewer answers four criteria across two stages. The meaning packet contains the original and candidate Hausa questions and the exact image. Compare referent, scope, presupposition, and naturalness without the source answer. The coordinator imports that response before they can export the answer packet. Mark whether the question is answerable from the image and whether the same Hausa reference is still correct. Mark a criterion **No** and explain uncertainty when you cannot establish it. Routine **Yes** selections need no note. Reviewers receive neither each other’s ratings nor model predictions. For adjudication only, the third evaluator sees both ratings and notes and explicitly assesses every revision. Approval after two wholly positive reviews needs no separate rationale. Explain any reviewer concern or rejection. Unanimous rejection of one criterion requires rejection or revision. A new revision has a new ID and needs two fresh independent ratings and adjudication.

## Prepare the pilot locally

Run from the repository root with the common locked environment and the prepared HaVQA candidate dataset. The default pilot randomly orders validation QA rows with a fixed seed, chooses at most one QA per image, and alternates eligibility strata for questions containing a hooked letter and other questions when available. Every selected QA receives one paraphrase assignment and one orthographic assignment. This intentionally balanced workflow pilot does not estimate benchmark-wide linguistic prevalence.

```sh
manifest=data/prepared-v1/candidate_image_disjoint.jsonl
pilot_dir=data/annotation-pilot
uv run --locked python tools/variant_annotations.py pilot \
  --manifest "$manifest" --output-dir "$pilot_dir" \
  --seed 42 --images 12 --actor-id pilot-drafter
```

The current local export is already in `data/annotation-pilot/`. It contains 24 awaiting-draft tasks, six each for orthographic and hooked-letter changes, and 12 for paraphrases. The verified source pool contains 142 validation images. No drafts, reviews, adjudications or approvals have been recorded. `pilot-plan.json` freezes the task IDs, source fingerprints, split, seed, and manifest and provenance hashes. `state-v001.json` is the empty initial state. Open the private `draft-current.html`, which contains the original Hausa prompts, answers, and raw images and opens without a network connection. A fresh pilot export calls this file `draft.html`. The tool creates new files with owner-only permissions and refuses to overwrite previous packets or state versions. Keep packets, returned submissions, and ledger files out of Git. HTML files embed source images and text, so share them only with authorized participants. Distribution settings on copied files are the coordinator’s responsibility.

For genuine Hausa examples, use the first few cards in the validation packet as training cases before starting independent review. The cards contain the real HaVQA Hausa question, reference, and matching image. Read the question aloud, identify the requested visual detail, and discuss what would make a candidate artificial or ambiguous. Return consensus examples to the training record only. Retain independent blind judgments in the study ledger.

## Collect and import each stage

Give the draft packet to the assigned drafter. Explain skips, revisions, spelling conventions and machine assistance. A routine human-authored paraphrase may leave notes blank. Partially completed packets may be downloaded and imported as separate batches. The form marks a blank note as `[No explanatory note entered]` for compatibility with the existing importer. Select `Machine-assisted` if software suggested, rewrote or translated the draft, and describe the assistance in the private notes. Review and adjudication still come from separate qualified humans, and the exported ledger preserves the drafting origin. Store the downloaded JSON with a unique name in the private pilot folder before importing it. These examples use shell helpers to avoid repeating the manifest path. [Independent reviewer packets](INDEPENDENT_REVIEW_PACKETS.md)

```sh
plan="$pilot_dir/pilot-plan.json"
tool() { uv run --locked python tools/variant_annotations.py "$@"; }
import_response() {
  tool ingest --manifest "$manifest" --plan "$plan" \
    --state "$pilot_dir/$1" --submission "$pilot_dir/$2" --output "$pilot_dir/$3"
}
make_packet() {
  tool packet --manifest "$manifest" --plan "$plan" --state "$pilot_dir/$1" \
    --stage "$2" --actor-id "$3" --output "$pilot_dir/$4"
}

import_response state-v001.json draft-return.json state-v002.json
make_packet state-v002.json review-meaning reviewer-a meaning-a.html
make_packet state-v002.json review-meaning reviewer-b meaning-b.html
import_response state-v002.json meaning-a-return.json state-v003.json
import_response state-v003.json meaning-b-return.json state-v004.json
make_packet state-v004.json review-answer reviewer-a answer-a.html
make_packet state-v004.json review-answer reviewer-b answer-b.html
import_response state-v004.json answer-a-return.json state-v005.json
import_response state-v005.json answer-b-return.json state-v006.json
make_packet state-v006.json adjudicate adjudicator-c adjudication.html
import_response state-v006.json adjudication-return.json state-v007.json
```

Send only the assigned HTML packet, then import the returned JSON before making the next stage. Files contain no network calls. Import checks source identity, assignment membership, revision checksum, stage order, conflicting roles and duplicate results. Signed consent, participant identity, and independent reading conditions still require coordinator oversight. If a rejected draft needs revision, use `make_packet state-v007.json revise pilot-drafter revise.html`, import the new JSON with a new state filename, and repeat the two reviews and adjudication for the revised item.

```sh
tool status --manifest "$manifest" --plan "$plan" --state "$pilot_dir/state-v007.json"
tool export-ledger --manifest "$manifest" --plan "$plan" \
  --state "$pilot_dir/state-v007.json" --output "$pilot_dir/development-ledger.json"
```

The status counts assignments, latest dispositions, completed independent review pairs and their pre-adjudication disagreements per criterion. Report denominators, who performed each role, skips and reasons, textual revisions, and any protocol deviations before interpreting coverage. The export requires a disposition for every assignment and at least one independently adjudicated approval. It is a development-only ledger for pipeline validation and cannot fill the test-variant cohort. The final human study needs its own approved sampling and access plan, execution by actual reviewers, and a versioned ledger. [Candidate research protocol](research-protocol.md)

## Build a test annotation packet after author approval

Archive the authors’ sampling rule and eligible QA selection before preparing test tasks. Write a UTF-8 JSON array with one `{"qa_id": integer, "variant_type": string}` object per approved assignment. Use `orthographic`, `hooked_letter`, or `paraphrase` in the core study. Use `code_switching` only for an explicitly approved exploratory assignment. Keep the selected IDs and signed records private.

The authors must provide a separate JSON record with these exact fields.

| Field | Contents |
| --- | --- |
| `schema_version`, `approved_for_annotation` | `1` and `true` after the authors make the decision |
| `decision_date`, `authors`, `protocol_revision` | ISO date, approving author names or identifiers as a JSON list, and the version of the scoped protocol |
| `manifest_sha256`, `assignments_sha256` | SHA-256 of the exact candidate manifest and UTF-8 assignment file |
| `prior_exposure` | An object with `assessment` and `near_duplicate_assessment` text from the authors and `excluded_image_ids`, a list matching the prepared manifest’s exclusions |

```sh
test_dir=data/annotation-test
tool benchmark --manifest "$manifest" \
  --assignments data/decisions/test-variant-assignments.json \
  --decision data/decisions/test-annotation-approval.json \
  --output-dir "$test_dir" --actor-id approved-drafter
```

For the same stage and export commands, point the shell helpers at `data/annotation-test/` and set `plan="$test_dir/benchmark-plan.json"`. Preserve the plan, original submissions, adjudications, skips, and final ledger separately. Use the final test ledger at the path named by the robustness config. Confirmatory planning requires a ledger scoped to the exact candidate manifest. Authors still have to approve the actual cohort and experiment after reviewing the annotation coverage and dispositions. [Approval package](PROTOCOL_APPROVAL.md)
