import csv
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from bgs.semantic_correction_development import correct, normalized


class SemanticCorrectionTests(unittest.TestCase):
    def test_normalization_and_behavioral_tie_order(self):
        self.assertEqual(normalized([3.0, 3.0])[0], [0.0, 0.0])
        self.assertEqual(normalized([None, None])[1], 'no_available_scores')
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'rs.csv'
            grouped = {'1': [
                {'impression_id': '1', 'user_id': 'u', 'news_id': 'a', 'behavioral_score': '1.0', 'behavioral_rank': '1'},
                {'impression_id': '1', 'user_id': 'u', 'news_id': 'b', 'behavioral_score': '1.0', 'behavioral_rank': '2'},
            ]}
            checks = correct(grouped, {'1': np.asarray([1.0, 0.0])},
                             {'a': np.asarray([1.0, 0.0]), 'b': np.asarray([1.0, 0.0])},
                             output, 'mind', time.monotonic() + 10)
            with output.open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual([row['corrected_rank'] for row in rows], ['1', '2'])
        self.assertFalse(any(row['position_changed'] == 'True' for row in rows))
        self.assertEqual(checks['instances_processed'], 1)


if __name__ == '__main__':
    unittest.main()
