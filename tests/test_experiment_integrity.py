"""Fast integrity checks for experiment protocols; no model training is performed."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE_DIR))

from anomaly_experiments import AnomalySettings, anomaly_metrics
from config import KDD_ATTACK_CATEGORIES
from open_set_experiments import OpenSetSettings, attack_family_groups
from preprocess import _encode_categoricals_train_only
from run_experiments import _stratified_limit
from train_baselines import _make_xgb
from utils import normal_class_index, to_binary_attack_labels


class LabelIntegrityTests(unittest.TestCase):
    def test_binary_mapping_uses_class_name_not_numeric_order(self):
        class_names = ["DoS", "BENIGN", "Probe"]
        labels = np.array([0, 1, 2, 1])

        self.assertEqual(normal_class_index(class_names), 1)
        np.testing.assert_array_equal(
            to_binary_attack_labels(labels, class_names),
            np.array([1, 0, 1, 0]),
        )

    def test_nsl_kdd_worm_is_r2l(self):
        self.assertEqual(KDD_ATTACK_CATEGORIES["worm"], "R2L")

    def test_open_set_excludes_normal_from_attack_families(self):
        groups = attack_family_groups(
            "nslkdd", ["DoS", "Probe", "R2L", "U2R", "normal"]
        )

        self.assertEqual(set(groups), {"DoS", "Probe", "R2L", "U2R"})
        self.assertNotIn(4, {index for indices in groups.values() for index in indices})


class ProtocolIntegrityTests(unittest.TestCase):
    def test_anomaly_metrics_use_calibrated_operating_point(self):
        metrics = anomaly_metrics(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.9, 0.8, 1.0]),
            threshold=0.85,
        )

        self.assertAlmostEqual(metrics["false_positive_rate"], 0.5)
        self.assertAlmostEqual(metrics["true_positive_rate"], 0.5)
        self.assertAlmostEqual(metrics["roc_auc"], 0.75)
        self.assertAlmostEqual(metrics["f1"], 0.5)

    def test_invalid_calibration_fraction_is_rejected(self):
        settings = AnomalySettings(calibration_size=0.5)
        with self.assertRaises(ValueError):
            settings.validate()

    def test_invalid_open_set_validation_fraction_is_rejected(self):
        settings = OpenSetSettings(inner_validation_size=0.0)
        with self.assertRaises(ValueError):
            settings.validate()


class PreprocessingIntegrityTests(unittest.TestCase):
    def test_zero_sample_limit_preserves_full_dataset(self):
        features = np.arange(30).reshape(10, 3)
        labels = np.array([0, 1] * 5)

        limited_features, limited_labels = _stratified_limit(
            features, labels, 0, 42
        )

        self.assertIs(limited_features, features)
        self.assertIs(limited_labels, labels)

    def test_unseen_test_category_maps_to_negative_one(self):
        train = pd.DataFrame({"protocol": ["tcp", "udp", "tcp"]})
        test = pd.DataFrame({"protocol": ["udp", "icmp"]})

        train_encoded, test_encoded, _ = _encode_categoricals_train_only(
            train, test, ["protocol"]
        )

        self.assertEqual(train_encoded["protocol"].tolist(), [0, 1, 0])
        self.assertEqual(test_encoded["protocol"].tolist(), [1, -1])

    def test_xgboost_objective_matches_task(self):
        self.assertEqual(_make_xgb(2).get_params()["objective"], "binary:logistic")
        self.assertEqual(_make_xgb(5).get_params()["objective"], "multi:softprob")

if __name__ == "__main__":
    unittest.main()
