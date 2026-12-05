"""Check score meaning using deliberately constructed survey responses."""
import unittest

import numpy as np
import pandas as pd

from run_analysis import PAIRS, fit_features


def respondent(importance=1, condition=1, hours=2):
    row = {p: importance for _, p, _ in PAIRS}
    row.update({a: condition for _, _, a in PAIRS[:-1]})
    row["working_hours_conditions"] = hours
    return row


class FitScoreTests(unittest.TestCase):
    def encode(self, row):
        _, _, flags, scores, _ = fit_features(pd.DataFrame([row]))
        return flags.iloc[0], scores.iloc[0]

    def test_met_and_strongly_unmet_endpoints(self):
        flags, scores = self.encode(respondent())
        self.assertTrue(flags.eq(0).all())
        self.assertTrue(scores.eq(0).all())
        flags, scores = self.encode(respondent(condition=5, hours=1))
        self.assertTrue(flags.eq(1).all())
        self.assertTrue(scores.eq(1).all())

    def test_neutral_condition_is_not_affirmed_and_has_lower_penalty(self):
        flags, scores = self.encode(respondent(condition=3))
        self.assertTrue(flags.iloc[:7].eq(1).all())
        self.assertAlmostEqual(scores.severity_score_7, 1 / 3)
        self.assertAlmostEqual(scores.weighted_severity_score_7, 1 / 3)

    def test_unimportant_attributes_do_not_create_shortfalls(self):
        flags, scores = self.encode(respondent(importance=5, condition=5, hours=1))
        self.assertTrue(flags.eq(0).all())
        self.assertTrue(scores.eq(0).all())

    def test_manual_weights_use_importance_not_outcomes(self):
        row = respondent(importance=5)
        row.update(imp_job_security=1, actual_job_secure=5, imp_income=2, actual_income_high=2)
        _, scores = self.encode(row)
        self.assertAlmostEqual(scores.unmet_share_7, 1 / 7)
        self.assertAlmostEqual(scores.severity_score_7, 1 / 7)
        self.assertAlmostEqual(scores.weighted_severity_score_7, 2 / 3)

    def test_missing_pair_does_not_become_zero(self):
        row = respondent()
        row["actual_job_secure"] = np.nan
        flags, scores = self.encode(row)
        self.assertTrue(np.isnan(flags.unmet_job_security))
        self.assertTrue(scores.isna().all())

    def test_invalid_categories_become_missing(self):
        row = respondent()
        row.update(imp_income=-1, actual_advancement_high=9)
        flags, scores = self.encode(row)
        self.assertTrue(np.isnan(flags.unmet_income))
        self.assertTrue(np.isnan(flags.unmet_advancement))
        self.assertTrue(scores.isna().all())

    def test_hours_direction_and_missingness_do_not_change_core_score(self):
        for hours, expected in [(1, 1), (2, 0), (3, 0), (np.nan, np.nan), (5, np.nan)]:
            flags, scores = self.encode(respondent(hours=hours))
            actual = flags.unmet_decide_hours
            self.assertTrue(np.isnan(actual)) if np.isnan(expected) else self.assertEqual(actual, expected)
            self.assertTrue(scores.eq(0).all())


if __name__ == "__main__":
    unittest.main()
