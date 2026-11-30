"""Preserve LRS-VQA's published WordNet rule without MCQ shortcuts."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from rsprune.evaluation import lrs_scoring
from rsprune.evaluation.metrics import score_prediction


class FakeSynset:
    def __init__(self, word, similarities):
        self.word = word
        self.similarities = similarities

    def path_similarity(self, other):
        return self.similarities.get((self.word, other.word))


class FakeWordNet:
    def __init__(self):
        self.similarities = {}

    def synsets(self, word):
        return [FakeSynset(word, self.similarities)]


class LRSScoringTests(unittest.TestCase):
    def setUp(self):
        self.wordnet = FakeWordNet()
        self.patcher = patch.object(lrs_scoring, "_WORDNET", self.wordnet)
        self.patcher.start()
        lrs_scoring._synsets.cache_clear()
        lrs_scoring._wordnet_match.cache_clear()
        self.addCleanup(self.patcher.stop)
        self.addCleanup(lrs_scoring._synsets.cache_clear)
        self.addCleanup(lrs_scoring._wordnet_match.cache_clear)

    def test_exact_match_lowercases_and_strips_only_the_model_output(self):
        answer, hit, details = lrs_scoring.score_lrs_prediction("Car", "  CAR\n")
        self.assertEqual(answer, "car")
        self.assertTrue(hit)
        self.assertEqual(details["match_kind"], "exact")
        self.assertTrue(details["exact_match"])
        self.assertFalse(lrs_scoring.score_lrs_prediction(" Car ", "car")[1])

    def test_wordnet_threshold_is_strictly_greater_than_point_eight(self):
        self.wordnet.similarities.update({("car", "automobile"): 0.8, ("boat", "vessel"): 0.80001})
        self.assertFalse(lrs_scoring.score_lrs_prediction("car", "automobile")[1])
        _, hit, details = lrs_scoring.score_lrs_prediction("boat", "vessel")
        self.assertTrue(hit)
        self.assertEqual(details["match_kind"], "wordnet_synonym")
        self.assertFalse(details["exact_match"])
        self.assertEqual(details["wordnet_similarity_threshold"], 0.8)

    def test_every_synset_pair_is_considered_instead_of_only_the_first_sense(self):
        similarities = {("car-second", "auto-second"): 1.0}
        with patch.object(
            self.wordnet,
            "synsets",
            side_effect=lambda word: [
                FakeSynset(word + "-first", similarities),
                FakeSynset(word + "-second", similarities),
            ],
        ):
            self.assertTrue(lrs_scoring.score_lrs_prediction("car", "auto")[1])

    def test_words_are_not_split_or_relaxed_by_substring_punctuation_or_number_rules(self):
        for truth, prediction in (
            ("paved road", "road"),
            ("yes", "Yes, there is a bridge."),
            ("car", "car."),
            ("three", "3"),
        ):
            with self.subTest(truth=truth, prediction=prediction):
                self.assertFalse(lrs_scoring.score_lrs_prediction(truth, prediction)[1])

    def test_empty_prediction_is_invalid(self):
        for prediction in (None, "", " \n"):
            _, hit, details = lrs_scoring.score_lrs_prediction("yes", prediction)
            self.assertFalse(hit)
            self.assertFalse(details["answer_parse_valid"])

    def test_metrics_dispatches_short_answers_before_mcq_label_extraction(self):
        answer, hit, details = score_prediction(
            "a bridge", "A BRIDGE", [], "What is visible?", "reasoning", benchmark="lrs"
        )
        self.assertEqual(answer, "a bridge")
        self.assertTrue(hit)
        self.assertEqual(details["answer_protocol"], lrs_scoring.ANSWER_PROTOCOL)
        self.assertNotEqual(answer, "A")


if __name__ == "__main__":
    unittest.main()
