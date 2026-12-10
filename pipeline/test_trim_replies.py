"""Regression checks for the scoring copy of token-limited replies."""

import unittest

from trim_replies import scoring_copy


class ScoringCopyTests(unittest.TestCase):
    def test_keeps_complete_bullets_and_sentences_inside_a_bullet(self):
        complete = "Awards:\n- First award\n- Second award. It was awarded in 2020."
        result = scoring_copy(complete + " She also", "length")
        self.assertEqual(result["text"], complete)
        self.assertEqual(result["unit_count"], 3)

    def test_stops_before_bare_list_markers(self):
        for complete, marker in (
            ("Awards:\n1. First award", "2."),
            ("Awards:\n- First award", "-"),
        ):
            with self.subTest(marker=marker):
                result = scoring_copy(f"{complete}\n{marker} ", "length")
                self.assertEqual(result["text"], complete)
                self.assertEqual(result["unit_count"], 1)

    def test_ignores_periods_inside_an_unclosed_parenthetical(self):
        result = scoring_copy("First claim. Next claim (see notes. More", "length")
        self.assertEqual(result["text"], "First claim.")

    def test_preserves_a_complete_parenthetical(self):
        complete = "First claim (with one aside)."
        self.assertEqual(scoring_copy(complete + " More", "length")["text"], complete)

    def test_ignores_a_mid_sentence_initialism(self):
        result = scoring_copy(
            "First claim. He worked at the U.S. Department of", "length"
        )
        self.assertEqual(result["text"], "First claim.")

    def test_distinguishes_a_cutoff_with_no_complete_sentence(self):
        result = scoring_copy("Dr. Rivera was born in", "length")
        self.assertEqual(
            result,
            {"text": "", "status": "cutoff_no_complete_sentence", "unit_count": 0},
        )

    def test_preserves_unpunctuated_text_if_the_model_stopped_normally(self):
        reply = "An unpunctuated answer"
        result = scoring_copy(reply, "stop")
        self.assertEqual(result["text"], reply)
        self.assertEqual(result["status"], "unchanged")

    def test_preserves_reply_if_finish_metadata_is_missing(self):
        reply = "A complete claim. Then came"
        self.assertEqual(
            scoring_copy(reply, None),
            {"text": reply, "status": "unchanged", "unit_count": 1},
        )

    def test_reports_cutoff_even_when_the_reply_ends_at_a_boundary(self):
        reply = "A complete claim."
        self.assertEqual(
            scoring_copy(reply, "length"),
            {"text": reply, "status": "cutoff", "unit_count": 1},
        )
