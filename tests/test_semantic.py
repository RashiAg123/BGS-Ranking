import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from bgs.semantic import build_item_embeddings, build_user_embeddings, read_mapping
from bgs.semantic_amazon import collect_metadata


class FakeModel:
    def encode(self, texts, **_kwargs):
        return np.asarray([[float(len(text)), float(sum(map(ord, text)) % 17)] for text in texts], dtype='float32')


class SemanticTests(unittest.TestCase):
    def test_metadata_stream_and_history_only_user_vector(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metadata = root / 'meta.jsonl'
            metadata.write_text(
                '{"parent_asin":"p1","title":"Keyboard","description":["Mechanical"],"features":["USB"],"categories":["Electronics"],"store":"Brand"}\n'
                'not json\n'
                '{"parent_asin":"other","title":"Unused"}\n', encoding='utf-8')
            matched, report = collect_metadata(metadata, {'p1', 'p2'})
            self.assertIn('Title: Keyboard', matched['p1'])
            self.assertEqual(report['unmatched_product_ids'], 1)
            self.assertEqual(report['malformed_metadata_lines'], 1)
            with patch('bgs.semantic.require_runtime', return_value=(np, None)):
                item_report = build_item_embeddings([('p1', 'one'), ('p2', 'two'), ('empty', '')], root / 'ids.jsonl', root / 'items.npy', FakeModel(), 2)
                self.assertEqual(item_report['embedded_items'], 2)
                mapping = read_mapping(root / 'ids.jsonl')
                rows = [{'user_id': 'u1', 'timestamp_ms': 1, 'product_id': 'p2', 'history': ['p1']}]
                user_report = build_user_embeddings(rows, mapping, root / 'items.npy', root / 'users.jsonl', root / 'users.npy', ('user_id', 'timestamp_ms'))
            vector = np.load(root / 'users.npy')[0]
            item = np.load(root / 'items.npy')[mapping['p1']]
            self.assertTrue(np.allclose(vector, item / np.linalg.norm(item)))
            self.assertEqual(user_report['history_items_with_embedding'], 1)
            self.assertNotIn('product_id', json.loads((root / 'users.jsonl').read_text()))


if __name__ == '__main__':
    unittest.main()
