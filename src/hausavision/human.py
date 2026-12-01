"""Human scoring templates and separation of automated flags from confirmed labels."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable

from .evaluation import Row

ERROR_TAXONOMY = frozenset({
    "visual_grounding", "counting", "object_recognition", "colour",
    "spatial_reasoning", "language_comprehension", "orthographic_sensitivity",
    "lexical_ambiguity", "grammatical_interpretation", "code_switching",
    "translation", "answer_generation", "language_mismatch", "hallucination",
    "reference_problem", "ambiguous_or_unanswerable", "uncertain_cause",
})


def error_candidates(scores: Iterable[Row], *, annotations: Iterable[Row] = ()) -> list[Row]:
    """Report automatic flags and independently adjudicated error labels separately."""
    annotations = list(annotations)
    review_index = {}
    for annotation in annotations:
        key = tuple(annotation.get(field) for field in ("model", "condition", "sample_id"))
        if not all(key) or key in review_index:
            raise ValueError(f"Invalid or duplicate error annotation key: {key}")
        raters = annotation.get("reviewer_ids")
        labels = annotation.get("error_labels")
        if (
            annotation.get("decision_status") not in {"accepted", "adjudicated"}
            or not isinstance(raters, list)
            or not all(isinstance(rater, str) and rater.strip() for rater in raters)
            or len(set(raters)) < 2
            or not isinstance(labels, list)
            or not all(isinstance(label, str) and label in ERROR_TAXONOMY for label in labels)
            or len(labels) != len(set(labels))
        ):
            raise ValueError(f"Invalid finalized error annotation for {key}")
        review_index[key] = annotation
    result = []
    seen = set()
    for score in scores:
        key = tuple(score[field] for field in ("model", "condition", "sample_id"))
        seen.add(key)
        if key in review_index:
            annotation = review_index[key]
            if annotation.get("answer_sha256", score["answer_sha256"]) != score["answer_sha256"]:
                raise ValueError(f"Human error annotation refers to a different answer for {key}")
        flags = []
        if score["status"] == "error":
            flags.append("inference_failed")
        else:
            if not score["answer"].strip():
                flags.append("empty_answer")
            if score["normalized_exact_match"] == 0:
                flags.append("lexical_mismatch")
            if score["semantic_correct"] is False:
                flags.append("human_semantic_incorrect")
            if score["language_compliant"] is False:
                flags.append("human_language_mismatch")
        if flags or key in review_index:
            result.append({
                **{field: score.get(field) for field in (
                    "model", "condition", "sample_id", "qa_id", "image_id", "category",
                    "question", "requested_language", "reference", "answer", "status",
                )},
                "detected_flags": flags,
                "human_error_labels": review_index[key]["error_labels"] if key in review_index else None,
            })
    if unknown := review_index.keys() - seen:
        raise ValueError(f"Error annotations absent from predictions: {sorted(unknown)}")
    return result


def answer_rating_templates(scores: Iterable[Row]) -> list[Row]:
    """List review tasks; human judgment values start unset."""
    return [
        {
            **{field: score.get(field) for field in (
                "model", "condition", "sample_id", "image_id", "question", "requested_language", "answer", "answer_sha256",
            )},
            "semantic_correct": None,
            "language_compliant": None,
            "error_labels": None,
            "reviewer_ids": [],
            "decision_status": "pending",
        }
        for score in scores if score["status"] == "ok"
    ]


def pair_rating_templates(pairs: Iterable[Row]) -> list[Row]:
    """List actual available answer pairs for independent human review."""
    return [
        {
            **{field: pair[field] for field in (
                "model", "baseline_condition", "challenger_condition", "baseline_sample_id",
                "challenger_sample_id", "image_id", "qa_id", "baseline_question", "challenger_question",
                "baseline_answer", "challenger_answer", "baseline_answer_sha256", "challenger_answer_sha256",
            )},
            "semantic_equivalent": None,
            "reviewer_ids": [],
            "decision_status": "pending",
        }
        for pair in pairs if pair["baseline_status"] == pair["challenger_status"] == "ok"
        and pair["baseline_answer"].strip() and pair["challenger_answer"].strip()
    ]


def blind_review_tasks(templates: Iterable[Row], *, seed: int) -> tuple[list[Row], list[Row]]:
    """Randomize tasks and comparison order; keep matching keys in a separate index."""
    templates = list(templates)
    randomizer = random.Random(seed)
    randomizer.shuffle(templates)
    blinded, private_key = [], []
    hidden = {"model", "condition", "sample_id", "baseline_condition", "challenger_condition",
              "baseline_sample_id", "challenger_sample_id", "qa_id", "answer_sha256",
              "baseline_answer_sha256", "challenger_answer_sha256"}
    for template in templates:
        task_id = f"{randomizer.getrandbits(128):032x}"
        key = {field: template[field] for field in hidden if field in template}
        task = {field: value for field, value in template.items() if field not in hidden}
        if "baseline_answer" in task:
            first, second = ("baseline", "challenger") if randomizer.getrandbits(1) else ("challenger", "baseline")
            key["answer_a_origin"] = first
            for field in ("answer", "question"):
                task[f"{field}_a"] = task.pop(f"{first}_{field}")
                task[f"{field}_b"] = task.pop(f"{second}_{field}")
        blinded.append(dict(task, task_id=task_id))
        private_key.append(dict(key, task_id=task_id))
    return blinded, private_key


def attach_review_keys(decisions: Iterable[Row], private_key: Iterable[Row]) -> list[Row]:
    """Join finalized blinded decisions to prediction keys for the scoring engine."""
    lookup = {}
    for key in private_key:
        task_id = key.get("task_id")
        if not isinstance(task_id, str) or not task_id or task_id in lookup:
            raise ValueError("Review key has a missing or duplicate task ID")
        lookup[task_id] = key
    finalized = []
    seen = set()
    for decision in decisions:
        task_id = decision.get("task_id")
        if task_id not in lookup or task_id in seen:
            raise ValueError("Review decision has an unknown or duplicate task ID")
        seen.add(task_id)
        finalized.append({**decision, **lookup[task_id]})
    return finalized


def cohens_kappa(judgments: Iterable[tuple[str | bool | None, str | bool | None]]) -> Row:
    """Compute nominal two-rater kappa with explicit missing and degeneracy counts."""
    judgments = list(judgments)
    paired = [(left, right) for left, right in judgments if left is not None and right is not None]
    count = len(paired)
    summary = {"total": len(judgments), "rated_by_both": count, "missing": len(judgments) - count,
               "raw_agreement": None, "kappa": None}
    if count:
        left_counts = Counter(left for left, _ in paired)
        right_counts = Counter(right for _, right in paired)
        agreement = sum(left == right for left, right in paired) / count
        expected = sum(left_count * right_counts[label] for label, left_count in left_counts.items()) / count ** 2
        summary.update(raw_agreement=agreement, kappa=(agreement - expected) / (1 - expected) if expected < 1 else None)
    return summary
