import unittest

from bgs.ranking_comparison_development import aggregate, classify_gain, evaluate_instance


def mind_row(item, rank, label):
    return {'impression_id': 'i', 'user_id': 'u', 'news_id': item, 'behavioral_score': '0.1',
            'behavioral_rank': str(rank), 'clicked': str(label)}


def rs_row(item, behavioral_rank, corrected_rank):
    return {'recommendation_instance_id': 'i', 'user_id': 'u', 'candidate_item_id': item,
            'behavioral_rank': str(behavioral_rank), 'corrected_rank': str(corrected_rank)}


class RankingComparisonTests(unittest.TestCase):
    def test_gain_classification_with_tolerance(self):
        self.assertEqual(classify_gain(0.1), 'beneficial')
        self.assertEqual(classify_gain(-0.1), 'harmful')
        self.assertEqual(classify_gain(1e-13), 'neutral')

    def test_alignment_and_gain(self):
        rb = [mind_row('a', 1, 0), mind_row('b', 2, 1)]
        rs = [rs_row('a', 1, 2), rs_row('b', 2, 1)]
        result, issue = evaluate_instance('mind', 'i', rb, rs)
        self.assertIsNone(issue)
        self.assertEqual(result['outcome'], 'beneficial')
        self.assertGreater(result['gain_ndcg_10'], 0)

    def test_candidate_set_mismatch_and_missing_label(self):
        _, issue = evaluate_instance('mind', 'i', [mind_row('a', 1, 1)], [rs_row('b', 1, 1)])
        self.assertEqual(issue['reason'], 'candidate_set_mismatch')
        row = mind_row('a', 1, 1)
        del row['clicked']
        _, issue = evaluate_instance('mind', 'i', [row], [rs_row('a', 1, 1)])
        self.assertEqual(issue['reason'], 'missing_or_invalid_ground_truth_label')

    def test_aggregate_counts_match_rows(self):
        rows = [
            {'outcome': 'beneficial', 'gain_ndcg_10': 0.2, 'rb_ndcg_5': 0, 'rs_ndcg_5': 1,
             'rb_ndcg_10': 0, 'rs_ndcg_10': 1, 'average_absolute_rank_displacement': 1, 'rank_changed_proportion': 1},
            {'outcome': 'neutral', 'gain_ndcg_10': 0, 'rb_ndcg_5': 1, 'rs_ndcg_5': 1,
             'rb_ndcg_10': 1, 'rs_ndcg_10': 1, 'average_absolute_rank_displacement': 0, 'rank_changed_proportion': 0},
            {'outcome': 'harmful', 'gain_ndcg_10': -0.2, 'rb_ndcg_5': 1, 'rs_ndcg_5': 0,
             'rb_ndcg_10': 1, 'rs_ndcg_10': 0, 'average_absolute_rank_displacement': 2, 'rank_changed_proportion': 1},
        ]
        summary = aggregate(rows, 2)
        self.assertEqual(summary['valid_instances_evaluated'], 3)
        self.assertEqual(summary['beneficial_instances'] + summary['neutral_instances'] + summary['harmful_instances'], 3)
        self.assertEqual(summary['instances_with_missing_or_invalid_evaluation_data'], 2)


if __name__ == '__main__':
    unittest.main()
