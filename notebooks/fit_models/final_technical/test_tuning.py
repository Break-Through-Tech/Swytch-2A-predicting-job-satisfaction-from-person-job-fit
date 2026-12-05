"""Check probability labels and the training-only threshold rule."""
import unittest
import numpy as np

from tune_models import choose_threshold, evaluate, load_data


class TuningTests(unittest.TestCase):
    def test_threshold_is_chosen_for_positive_f1(self):
        threshold, _ = choose_threshold(np.array([0, 0, 1, 1]), np.array([.1, .2, .3, .4]))
        self.assertAlmostEqual(threshold, .3)

    def test_threshold_changes_decisions_not_ranking(self):
        truth = np.array([0, 0, 1, 1])
        probability = np.array([[.9, .1], [.8, .2], [.7, .3], [.6, .4]])
        default, _ = evaluate(truth, probability, np.array([0, 1]), .5)
        tuned, pred = evaluate(truth, probability, np.array([0, 1]), .3)
        self.assertEqual(default["average_precision"], tuned["average_precision"])
        self.assertEqual(tuned["top_f1"], 1)
        np.testing.assert_array_equal(pred, truth)

    def test_four_class_labels_start_at_one(self):
        labels = np.array([1, 2, 3, 4])
        probability = np.eye(4) * .9 + .025
        probability /= probability.sum(axis=1, keepdims=True)
        result, pred = evaluate(labels, probability, labels, .5)
        np.testing.assert_array_equal(pred, labels)
        self.assertEqual(result["macro_f1"], 1)
        self.assertEqual(result["average_precision"], 1)

    def test_original_split_and_no_target_predictors(self):
        df, X, variants, targets, train, test = load_data()
        self.assertEqual((len(train), len(test)), (2742, 914))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(X) & {"job_satisfaction", "cumu_id", "ONET_SOC_CODE", "isco08"})
        self.assertEqual(int((targets["Binary"][test] == 1).sum()), 156)
        self.assertEqual(len(variants), 4)


if __name__ == "__main__":
    unittest.main()
