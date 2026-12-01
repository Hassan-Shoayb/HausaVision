"""Approval gate tests with synthetic candidates and reviewer identities."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hausavision import annotations as ann


ROW = {"dataset_revision": "fixture", "qa_id": 1, "image_id": "fixture-image", "source_split": "test",
       "ques_en": "fixture", "ans_en": "fixture", "ques_ha": "fixture source", "ans_ha": "fixture",
       "image_path": "fixture.img"}
CRITERIA = dict.fromkeys(ann.CRITERIA, True)


class AnnotationTests(unittest.TestCase):
    def test_only_latest_adjudicated_revision_can_enter_evaluation(self):
        ledger = ann.new_store()
        entry = ann.add_candidate(ledger, ROW, candidate_id="fixture", variant_type="paraphrase",
                                  question="synthetic revision one", author_id="author", origin="machine_assisted")
        variant_id = entry["variant_id"]
        self.assertEqual(ann.approved_variants(ledger, [ROW]), [])
        self.assertNotIn("reference_answer", ann.review_packet(ledger, [ROW], "reviewer-a")[0])
        self.assertEqual(ann.review_packet(ledger, [ROW], "author"), [])
        with self.assertRaisesRegex(ValueError, "authors cannot"):
            ann.add_review(ledger, variant_id=variant_id, reviewer_id="author", judgments=CRITERIA, notes="fixture")
        for reviewer in ("reviewer-a", "reviewer-b"):
            ann.add_review(ledger, variant_id=variant_id, reviewer_id=reviewer, judgments=CRITERIA, notes="fixture")
        self.assertEqual(ann.approved_variants(ledger, [ROW]), [])
        with self.assertRaisesRegex(ValueError, "separate adjudicator"):
            ann.add_adjudication(ledger, variant_id=variant_id, adjudicator_id="reviewer-a",
                                approved=True, rationale="fixture")
        ann.add_adjudication(ledger, variant_id=variant_id, adjudicator_id="adjudicator", approved=True,
                            rationale="fixture")
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "annotations-v001.json"
            ann.save_store(path, ledger, [ROW])
            self.assertEqual(ann.load_approved_variants(path, [ROW]), [entry])
            with self.assertRaises(FileExistsError):
                ann.save_store(path, ledger, [ROW])
            with self.assertRaisesRegex(ValueError, "source provenance"):
                ann.load_approved_variants(path, [{**ROW, "image_id": "substitute"}])

        next_revision = ann.add_candidate(ledger, ROW, candidate_id="fixture", variant_type="paraphrase",
                                         question="synthetic revision two", author_id="author", origin="human")
        self.assertEqual(next_revision["revision"], 2)
        self.assertEqual(ann.approved_variants(ledger, [ROW]), [])
        self.assertEqual(ann.annotation_summary(ledger, [ROW])["latest_states"], {"unreviewed": 1})
