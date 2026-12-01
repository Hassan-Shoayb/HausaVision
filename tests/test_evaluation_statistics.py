"""Synthetic software fixtures only. These records have no research meaning."""

import tempfile
import unittest
from pathlib import Path

from hausavision.evaluation import (
    character_similarity, evaluate_predictions, normalize_answer, pair_scores,
    summarize_scores, token_f1,
)
from hausavision.figures import generate_publication_artifacts
from hausavision.human import (
    answer_rating_templates, attach_review_keys, blind_review_tasks, cohens_kappa,
    error_candidates, pair_rating_templates,
)
from hausavision.statistics import analyze_experiment, analyze_pairs, holm_adjust


def prediction(qa, condition, answer, *, variant=None, status="ok", sample=None, image=None, validated=True):
    return {
        "model": "synthetic_model", "condition": condition, "qa_id": str(qa),
        "sample_id": sample or str(qa), "image_id": image or f"image-{qa}",
        "category": "synthetic_category", "question": "synthetic prompt",
        "requested_language": "en" if condition == "english_image" else "ha",
        "answer": answer, "reference": "target", "status": status,
        "run_mode": "confirmatory", "manifest_sha256": "synthetic-manifest",
        "approval_sha256": "synthetic-approval", "run_id": "synthetic-run",
        "variant_type": variant, "severity": "synthetic" if variant else None,
        "validation_status": "validated" if variant and validated else None,
        "variant_provenance": {"id": sample} if variant and validated else None,
    }


class EvaluationTests(unittest.TestCase):
    def test_conservative_unicode_and_manual_overrides(self):
        self.assertEqual(normalize_answer("  ƘAFA   ƳA  "), "ƙafa ƴa")
        self.assertNotEqual(normalize_answer("ƙafa"), normalize_answer("kafa"))
        self.assertNotEqual(normalize_answer("ɓ ɗ ƴ"), normalize_answer("b d y"))
        self.assertEqual(normalize_answer("e\u0301"), normalize_answer("é"))
        self.assertEqual(normalize_answer("10.5", strip_terminal_punctuation=True), "10.5")
        self.assertEqual(normalize_answer("ƙ", character_replacements={"ƙ": "k"}), "k")
        self.assertAlmostEqual(token_f1("x x", "x y"), 0.5)
        self.assertAlmostEqual(character_similarity("abc", "ac"), 2 / 3)

    def test_failures_unavailable_for_lexical_scores_but_present_in_operational_rate(self):
        inputs = [
            prediction(1, "hausa_image", " TARGET "),
            prediction(2, "hausa_image", None, status="error"),
            prediction(3, "hausa_image", ""),
        ]
        scored = evaluate_predictions(inputs)
        self.assertEqual(scored[0]["raw_exact_match"], 0)
        self.assertEqual(scored[0]["normalized_exact_match"], 1)
        self.assertIsNone(scored[1]["normalized_exact_match"])
        self.assertEqual(scored[2]["normalized_exact_match"], 0)
        summary = summarize_scores(scored)[0]
        self.assertEqual(summary["operational_exact_match"], 1 / 3)
        self.assertEqual(summary["normalized_exact_match"], 1 / 2)
        self.assertEqual(summary["failed"], 1)
        self.assertIsNone(summary["language_compliant"])
        self.assertEqual(len(error_candidates(scored)), 2)

    def test_pairing_rejects_missing_wrong_image_or_mixed_provenance(self):
        english = prediction(1, "english_image", "target")
        hausa = prediction(1, "hausa_image", "target")
        for alternate in (
            prediction(2, "hausa_image", "target"),
            prediction(1, "hausa_image", "target", image="different"),
            dict(hausa, run_id="different-run"),
        ):
            with self.subTest(alternate=alternate):
                with self.assertRaises(ValueError):
                    pair_scores(evaluate_predictions([english, alternate]), "synthetic_model", "english_image", "hausa_image")
        with self.assertRaisesRegex(ValueError, "confirmatory"):
            pair_scores(evaluate_predictions([dict(english, run_mode="exploratory"), hausa]),
                        "synthetic_model", "english_image", "hausa_image")

    def test_human_rating_tasks_are_blinded_and_bound_to_predicted_answers(self):
        scores = evaluate_predictions([
            prediction(1, "hausa_image", "target"),
            prediction(1, "hausa_variant", "other", variant="paraphrase", sample="variant"),
        ])
        pairs = pair_scores(scores, "synthetic_model", "hausa_image", "hausa_variant")
        tasks, key = blind_review_tasks(answer_rating_templates(scores) + pair_rating_templates(pairs), seed=42)
        self.assertTrue(all("model" not in task and "condition" not in task for task in tasks))
        paired_task = next(task for task in tasks if "semantic_equivalent" in task)
        self.assertEqual({paired_task["answer_a"], paired_task["answer_b"]}, {"target", "other"})
        rating = attach_review_keys([dict(paired_task, semantic_equivalent=False, decision_status="adjudicated",
                                          reviewer_ids=["one", "two"])], key)
        rated = pair_scores(scores, "synthetic_model", "hausa_image", "hausa_variant", pair_ratings=rating)
        self.assertEqual(rated[0]["semantic_non_equivalent"], 1)
        with self.assertRaisesRegex(ValueError, "stored challenger answer"):
            pair_scores(scores, "synthetic_model", "hausa_image", "hausa_variant",
                        pair_ratings=[dict(rating[0], challenger_answer_sha256="stale")])
        error_rating = dict(
            model="synthetic_model", condition="hausa_variant", sample_id="variant",
            decision_status="accepted", reviewer_ids=["one", "two"], error_labels=["counting"],
        )
        self.assertEqual(error_candidates(scores, annotations=[error_rating])[0]["human_error_labels"], ["counting"])
        self.assertEqual(cohens_kappa([(True, True), (False, False), (None, True)])["kappa"], 1)
        self.assertIsNone(cohens_kappa([(True, True)])["kappa"])

    def test_nested_variants_are_weighted_per_qa_and_invalid_variant_is_excluded(self):
        scores = evaluate_predictions([
            prediction(1, "hausa_image", "target"),
            prediction(2, "hausa_image", "target"),
            prediction(1, "hausa_variant", "wrong", variant="orthography", sample="v1"),
            prediction(1, "hausa_variant", "wrong", variant="hooked_letter", sample="v2"),
            prediction(2, "hausa_variant", "target", variant="orthography", sample="v3"),
            prediction(2, "hausa_variant", "wrong", variant="orthography", sample="pending", validated=False),
        ])
        pairs = pair_scores(scores, "synthetic_model", "hausa_image", "hausa_variant", variant_type="orthographic")
        self.assertEqual(len(pairs), 3)
        self.assertIn("hooked_letter", {pair["variant_subtype"] for pair in pairs})
        statistics = analyze_pairs(pairs, replicates=100, min_clusters=2)
        self.assertEqual(statistics["operational_difference"], 0.5)
        self.assertEqual(statistics["eligible_base_qas"], 2)
        self.assertEqual(statistics["correct_to_incorrect_given_initially_correct"], 0.5)
        self.assertIsNone(statistics["incorrect_to_correct_given_initially_incorrect"])


class StatisticsAndFigureTests(unittest.TestCase):
    def _scores(self):
        inputs = []
        for number in range(12):
            image = f"image-{number // 2}"
            inputs += [
                prediction(number, "english_image", "target", image=image),
                prediction(number, "hausa_image", "other" if number < 5 else "target", image=image),
            ]
        inputs.append(prediction(0, "hausa_variant", None, image="image-0", status="error",
                                 variant="orthographic", sample="variant-0"))
        return evaluate_predictions(inputs)

    def test_clustered_estimates_are_repeatable_and_family_includes_unavailable_tests(self):
        scores = self._scores()
        with self.assertRaisesRegex(ValueError, "planned_models"):
            analyze_experiment(scores, run_test=True)
        options = dict(replicates=200, min_clusters=3, run_test=True, planned_models=["synthetic_model"])
        analyses = analyze_experiment(scores, **options)
        self.assertEqual(analyses, analyze_experiment(scores, **options))
        language, orthography, paraphrase = analyses
        self.assertAlmostEqual(language["estimate"], 5 / 12)
        self.assertEqual(language["image_groups"], 6)
        self.assertIsNotNone(language["lower_95"])
        self.assertIsNotNone(language["p_value"])
        self.assertEqual(language["holm_planned_tests"], 2)
        self.assertIsNone(orthography["p_value"])
        self.assertEqual(orthography["lexical_lower_missing_bounds"], -1)
        self.assertEqual(orthography["lexical_upper_missing_bounds"], 0)
        self.assertEqual(paraphrase["primary_outcome"], "semantic_non_equivalence")
        self.assertIsNone(paraphrase["estimate"])
        self.assertEqual(holm_adjust([0.01, None, 0.03]), [0.03, None, 0.06])

    def test_publication_artifacts_render_observed_data_and_escape_tex(self):
        scores = self._scores()
        pairs = pair_scores(scores, "synthetic_model", "hausa_image", "hausa_variant", variant_type="orthographic")
        analyses = analyze_experiment(scores, replicates=50, min_clusters=3)
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = generate_publication_artifacts(
                tmp, scores, analyses=analyses, pairs=pairs,
                dataset_rows=[{"split": "synthetic"}], error_rows=[
                    {"model": "synthetic_model", "human_error_labels": ["counting"]},
                ],
            )
            names = {path.name for path in artifacts}
            for figure in ("model_comparison", "english_hausa", "cross_lingual_gap", "robustness_heatmap",
                           "perturbation_severity", "confidence_intervals", "dataset_distribution", "error_distribution"):
                self.assertTrue(all(f"{figure}.{suffix}" in names for suffix in ("pdf", "svg", "png")))
            self.assertIn(r"synthetic\_model", (Path(tmp) / "condition_scores.tex").read_text())
            self.assertTrue((Path(tmp) / "english_hausa.pdf").read_bytes().startswith(b"%PDF"))
            self.assertTrue((Path(tmp) / "english_hausa.png").read_bytes().startswith(b"\x89PNG"))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(all(path.suffix in {".csv", ".tex"} for path in generate_publication_artifacts(tmp, [])))


if __name__ == "__main__":
    unittest.main()
