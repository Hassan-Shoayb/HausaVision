# Reduced variant packets

The exact cohort and deterministic assignments are approved. The 20 one-image QA draws each receive one spelling change and one Hausa paraphrase. Each author handles ten of each and checks the other author’s candidates. Cross-author checking and consensus support an exploratory benchmark. Both authors’ initial records are preserved.

Open your own private `draft-with-suggestions-…html` under `data/exploratory-reduced/variant-work/`. Each card has one machine-assisted suggestion. Review the image, source question and reference. Use or edit the suggestion only if it preserves the question and answer. The **Use suggestion as draft** button fills editable text and its provenance. Choose your own disposition. Leave a short reason for skips, uncertainty or concerns. To skip a previously applied suggestion, clear the question and origin. Save the complete download and keep the original private. The plain `draft-…html` packets remain available for drafting from scratch.

```sh
umask 077
MANIFEST=data/exploratory-reduced/candidate_image_disjoint.jsonl
WORK=data/exploratory-reduced/variant-work
LEDGER=data/exploratory-reduced/ledger.json
variant() { .venv/bin/python tools/two_author_variants.py "$@"; }

HASSAN_DRAFT="$WORK/hausavision-draft-hassan-shaibu-complete.json"
JIBRIN_DRAFT="$WORK/hausavision-draft-jibrin-abdullahi-dallatu-complete.json"
variant review --manifest "$MANIFEST" --work "$WORK" --returns "$HASSAN_DRAFT" "$JIBRIN_DRAFT"
```

Move the downloaded files to `WORK` or point the two variables at their actual locations. Open only your own resulting `review-…html` and save your complete review JSON. A progress export can reopen in the same HTML. If one cross-check packet has zero candidates, supply only the existing return.

```sh
HASSAN_REVIEW="$WORK/hausavision-review-hassan-shaibu-complete.json"
JIBRIN_REVIEW="$WORK/hausavision-review-jibrin-abdullahi-dallatu-complete.json"
variant consensus --manifest "$MANIFEST" --work "$WORK" --returns "$HASSAN_REVIEW" "$JIBRIN_REVIEW"
```

For flagged cases, open the two resulting `consensus-…html` packets after discussion and save each person’s own decision. Use the exact export filenames below or their actual locations. Omit `--consensus` and its two paths if there are no approved consensus decisions.

```sh
variant finalize --manifest "$MANIFEST" --work "$WORK" --returns "$HASSAN_REVIEW" "$JIBRIN_REVIEW" \
  --consensus "$WORK/hausavision-consensus-hassan-shaibu-complete.json" \
              "$WORK/hausavision-consensus-jibrin-abdullahi-dallatu-complete.json" --output "$LEDGER"
```

For spelling changes, keep the intended words and referent fixed. For paraphrases, keep the same meaning, scope and warranted image answer. The checker records meaning and naturalness before revealing the reference, then separately records answerability and reference preservation. Keep notes for concerns and any machine assistance. Discuss flagged cases only after locking the cross-check. Each author records their own consensus disposition and reason. When wording must change or the authors cannot agree, the latest exact candidate remains uncertain or rejected and stays out of inference. The final command reports those counts by family and publishes a new immutable ledger. Keep original returns and approvals private. [Approval and custody sequence](PROTOCOL_APPROVAL.md)
