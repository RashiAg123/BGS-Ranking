import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from bgs.amazon_baseline import run
from bgs.amazon_preprocess import preprocess


HEADER = 'user_id,parent_asin,rating,timestamp,history\n'


class AmazonPipelineTests(unittest.TestCase):
    def test_subset_preprocessing_and_next_item_ranking(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            data, processed, output = root / 'Amazon', root / 'processed', root / 'baseline'
            data.mkdir()
            (data / 'Electronics.train.csv').write_text(HEADER +
                'u1,p1,5,1000,\n'
                'u1,p2,4,2000,p1\n'
                'u2,p3,5,1000,\n'
                'u2,p4,5,2000,p3\n'
                'u3,p5,5,1000,\n'
                'u1,p2,4,2000,p1\n'
                'bad,,5,3000,p1\n', encoding='utf-8')
            (data / 'Electronics.valid.csv').write_text(HEADER +
                'u1,p3,5,3000,p1 p2\n'
                'u2,p1,5,3000,p3 p4\n'
                'u3,p1,5,3000,p5\n', encoding='utf-8')
            (data / 'Electronics.test.csv').write_text(HEADER +
                'u1,p4,5,4000,p1 p2 p3\n'
                'u2,p2,5,4000,p3 p4 p1\n', encoding='utf-8')
            preprocess(data, processed, max_users=2)
            stats = json.loads((processed / 'statistics.json').read_text())
            self.assertEqual(stats['selection']['selected_users'], 2)
            self.assertEqual(stats['train']['duplicate_rows_dropped'], 1)
            self.assertEqual(stats['train']['malformed_rows'], 1)
            self.assertEqual(stats['valid']['clean_rows'], 2)
            self.assertTrue(stats['chronology']['train_before_valid'])
            run(processed, output, negative_count=2, seed=7)
            report = json.loads((output / 'report.json').read_text())
            self.assertEqual(report['validation']['checks']['evaluations'], 2)
            self.assertEqual(report['test']['checks']['evaluations'], 2)
            self.assertEqual(report['validation']['fit']['time_rule'], 'Each evaluation uses source events strictly earlier than its own timestamp')
            with (output / 'rb_valid.csv').open(newline='') as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 4)  # The small catalog leaves one eligible negative per event.
            for user in ('u1', 'u2'):
                group = [row for row in rows if row['user_id'] == user]
                self.assertEqual([int(row['behavioral_rank']) for row in group], [1, 2])
                self.assertEqual(sum(int(row['is_target']) for row in group), 1)
            before = [(row['user_id'], row['candidate_product_id'], row['behavioral_score']) for row in rows]
            # Test interactions are future data and must not affect validation ranks.
            (data / 'Electronics.test.csv').write_text(HEADER + 'u1,future,5,9000,p1 p2 p3\n', encoding='utf-8')
            preprocess(data, processed, max_users=2)
            run(processed, output, negative_count=2, seed=7)
            with (output / 'rb_valid.csv').open(newline='') as source:
                after = [(row['user_id'], row['candidate_product_id'], row['behavioral_score']) for row in csv.DictReader(source)]
            self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
