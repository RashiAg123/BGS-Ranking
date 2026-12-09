import csv
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from bgs.baseline import run
from bgs.metrics import ranking_metrics
from bgs.preprocess import preprocess, records


class PipelineTests(unittest.TestCase):
    def test_metrics(self):
        values = ranking_metrics([0, 1, 0, 0, 0, 1])
        self.assertEqual(values['Recall@5'], 0.5)
        self.assertEqual(values['Recall@10'], 1)
        self.assertEqual(values['MRR@5'], 0.5)
        self.assertAlmostEqual(values['NDCG@5'], (1 / math.log2(3)) / (1 + 1 / math.log2(3)))
        self.assertTrue(all(v == 0 for v in ranking_metrics([0, 0]).values()))

    def test_cleaning_and_label_independence(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            data, processed, output = root / 'data', root / 'processed', root / 'baseline'
            for split in ('train', 'dev'):
                folder = data / f'MINDsmall_{split}'
                folder.mkdir(parents=True)
                (folder / 'news.tsv').write_text('N1\tc\ts\ttitle\t\turl\t[]\t[]\nN2\tc\ts\ttitle\t\turl\t[]\t[]\n')
            train = data / 'MINDsmall_train/behaviors.tsv'
            dev = data / 'MINDsmall_dev/behaviors.tsv'
            train.write_text('1\tU1\t11/11/2019 9:00:00 AM\tN1 N2 N1 invalid\tN2-1\n'
                             '2\tU2\t11/15/2019 9:00:00 AM\tN99\tN1-1\n'
                             'bad\trow\n')
            dev.write_text('1\tU3\t11/14/2019 9:00:00 AM\tN1\tN2-1 N99-0\n'
                           '2\tU4\t11/14/2019 9:00:00 AM\t\tN2-0 N99-1\n')
            preprocess(data, processed)
            rows = list(records(processed / 'train.jsonl'))
            self.assertEqual(rows[0]['history'], ['N1', 'N2'])
            stats = json.loads((processed / 'statistics.json').read_text())
            self.assertEqual(stats['train/behaviors.tsv']['dropped_rows'], 1)
            self.assertEqual(stats['dev/behaviors.tsv']['empty_histories'], 1)
            run(processed, output)
            def predictions():
                with (output / 'rb_dev.csv').open() as stream:
                    return [(r['impression_id'], r['news_id'], r['behavioral_score'], r['behavioral_rank'])
                            for r in csv.DictReader(stream)]
            before = predictions()
            self.assertEqual(before[0], ('1', 'N2', '1.0', '1'))
            report = json.loads((output / 'metrics.json').read_text())
            self.assertEqual(report['excluded_training_rows_at_or_after_dev_start'], 1)
            # Alter all impression labels and future training history. Scores must stay identical.
            train.write_text(train.read_text().replace('N2-1', 'N2-0').replace('\tN99\t', '\tN1 N2\t'))
            dev.write_text(dev.read_text().replace('N2-1 N99-0', 'N2-0 N99-1'))
            preprocess(data, processed)
            run(processed, output)
            self.assertEqual(before, predictions())
            before_mtime = (output / 'rb_dev.csv').stat().st_mtime_ns
            preprocess(data, processed)
            run(processed, output)
            self.assertEqual(before_mtime, (output / 'rb_dev.csv').stat().st_mtime_ns)


if __name__ == '__main__':
    unittest.main()
