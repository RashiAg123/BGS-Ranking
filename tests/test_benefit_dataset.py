import unittest
from bgs.benefit_dataset_development import features

class BenefitTests(unittest.TestCase):
    def rows(self):
        return [dict(candidate_item_id=str(i),behavioral_score=str(2-i),semantic_score=str(i),semantic_score_available='True',behavioral_rank=str(i+1),corrected_rank=str(2-i),normalized_behavioral_score=str(1-i),normalized_semantic_score=str(i)) for i in range(2)]
    def test_features_and_outcome_independence(self):
        rows=self.rows()
        before=features(rows,3)
        for r in rows:
            r.update(clicked='1',gain='999',benefit='1')
        self.assertEqual(before,features(rows,3))
        self.assertEqual(before['score_correlation'],-1)
        self.assertEqual(before['changed_percentage'],100)
    def test_missing_and_constant_scores(self):
        rows=self.rows()
        rows[0]['semantic_score_available']='False'
        with self.assertRaises(ValueError): features(rows,0)
        rows=self.rows()
        for r in rows: r['behavioral_score']='0'
        self.assertEqual(features(rows,0)['score_correlation_defined'],0)
