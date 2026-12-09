import csv
import json
import unittest
from collections import defaultdict
from pathlib import Path

from bgs.main_experiment import FEATURE_COLUMNS, classify, fixed_partition, minmax


ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


class MainExperimentTests(unittest.TestCase):
    def test_split_normalization_and_outcomes(self):
        split = fixed_partition([f'u{i}' for i in range(500)], 500, 42)
        self.assertEqual({name: len(values) for name, values in split.items()},
                         {'train': 300, 'validation': 100, 'test': 100})
        self.assertFalse(set(split['train']) & set(split['validation']))
        self.assertFalse(set(split['train']) & set(split['test']))
        self.assertFalse(set(split['validation']) & set(split['test']))
        self.assertEqual(minmax([2.0, 4.0, 3.0]), [0.0, 1.0, 0.5])
        self.assertEqual(minmax([1.0, 1.0]), [0.0, 0.0])
        self.assertEqual([classify(x) for x in (0.1, 0.0, -0.1)],
                         ['beneficial', 'neutral', 'harmful'])

    def test_saved_outputs_are_aligned_and_gate_is_exact(self):
        for dataset in ('mind', 'amazon'):
            base = ROOT / 'outputs/main_experiment' / dataset
            manifest = rows(base / 'sample_manifest.csv')
            features = rows(base / 'benefit_features.csv')
            labels = rows(base / 'benefit_labels.csv')
            final = rows(base / 'per_instance_final_results.csv')
            aggregate = json.loads((base / 'aggregate_metrics.json').read_text())
            self.assertEqual(len(manifest), 500)
            self.assertEqual(len(features), 500)
            self.assertEqual(len(labels), 500)
            self.assertEqual(len(final), 100)
            self.assertEqual(set(features[0]) - {'instance_id', 'user_id', 'experiment_split'},
                             set(FEATURE_COLUMNS))
            forbidden = {'benefit', 'gain', 'harm', 'ndcg', 'label', 'clicked', 'target'}
            self.assertFalse(any(any(word in name.lower() for word in forbidden)
                                 for name in FEATURE_COLUMNS))
            users = defaultdict(set)
            for row in features:
                users[row['experiment_split']].add(row['user_id'])
            self.assertFalse(users['train'] & users['validation'])
            self.assertFalse(users['train'] & users['test'])
            self.assertFalse(users['validation'] & users['test'])
            self.assertEqual(aggregate['test_instances'], 100)
            self.assertEqual(aggregate['semantic_corrections_accepted'] +
                             aggregate['behavioral_rankings_retained'], 100)
            self.assertEqual(sum(int(row['harm_semantic']) for row in final),
                             round(aggregate['semantic_harm_rate'] * 100))
            self.assertEqual(sum(int(row['harm_gated']) for row in final),
                             round(aggregate['gated_harm_rate'] * 100))
            for row in final:
                expected = (float(row['rs_NDCG@10']) if row['selected_ranking'] == 'Rs'
                            else float(row['rb_NDCG@10']))
                self.assertAlmostEqual(float(row['rf_NDCG@10']), expected)
                probability = float(row['predicted_benefit_probability'])
                self.assertGreaterEqual(probability, 0.0)
                self.assertLessEqual(probability, 1.0)


if __name__ == '__main__':
    unittest.main()
