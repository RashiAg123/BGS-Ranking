"""Step 5: compare existing Rb and Rs rankings for the 20-instance development samples."""
import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .metrics import ranking_metrics
from .semantic import save_json

VERSION = 1
GAIN_TOLERANCE = 1e-12
METRIC_KEYS = ('Recall@5', 'Recall@10', 'MRR@5', 'MRR@10', 'NDCG@5', 'NDCG@10')


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        yield from csv.DictReader(stream)


def classify_gain(gain, tolerance=GAIN_TOLERANCE):
    if gain > tolerance:
        return 'beneficial'
    if gain < -tolerance:
        return 'harmful'
    return 'neutral'


def _group_rs(path):
    grouped = defaultdict(list)
    for row in read_csv(path):
        grouped[row['recommendation_instance_id']].append(row)
    return grouped


def _selected_baseline(path, dataset, selected):
    grouped = defaultdict(list)
    for row in read_csv(path):
        instance_id = row['impression_id'] if dataset == 'mind' else f'{row["user_id"]}:{row["timestamp_ms"]}'
        if instance_id in selected:
            grouped[instance_id].append(row)
    return grouped


def _error(reason, **details):
    return {'reason': reason} | details


def evaluate_instance(dataset, instance_id, rb_rows, rs_rows, tolerance=GAIN_TOLERANCE):
    """Validate one candidate set and return its Rb/Rs metrics, or a precise issue."""
    if not rb_rows:
        return None, _error('missing_behavioral_ranking', instance_id=instance_id)
    if not rs_rows:
        return None, _error('missing_semantic_corrected_ranking', instance_id=instance_id)
    candidate_key = 'news_id' if dataset == 'mind' else 'candidate_product_id'
    label_key = 'clicked' if dataset == 'mind' else 'is_target'
    rb = {}
    for row in rb_rows:
        item_id = row.get(candidate_key)
        label = row.get(label_key)
        if not item_id or label not in ('0', '1'):
            return None, _error('missing_or_invalid_ground_truth_label', instance_id=instance_id, candidate_item_id=item_id)
        if item_id in rb:
            return None, _error('duplicate_behavioral_candidate', instance_id=instance_id, candidate_item_id=item_id)
        rb[item_id] = row
    rs = {}
    for row in rs_rows:
        item_id = row.get('candidate_item_id')
        if not item_id:
            return None, _error('missing_corrected_candidate_id', instance_id=instance_id)
        if item_id in rs:
            return None, _error('duplicate_corrected_candidate', instance_id=instance_id, candidate_item_id=item_id)
        rs[item_id] = row
    if set(rb) != set(rs):
        return None, _error('candidate_set_mismatch', instance_id=instance_id,
                            behavioral_only=sorted(set(rb) - set(rs)), corrected_only=sorted(set(rs) - set(rb)))
    user_ids = {row.get('user_id') for row in rb_rows} | {row.get('user_id') for row in rs_rows}
    if len(user_ids) != 1 or None in user_ids:
        return None, _error('user_id_mismatch', instance_id=instance_id)
    count = len(rb)
    try:
        rb_order = sorted(rb, key=lambda item: int(rb[item]['behavioral_rank']))
        rs_order = sorted(rs, key=lambda item: int(rs[item]['corrected_rank']))
        if [int(rb[item]['behavioral_rank']) for item in rb_order] != list(range(1, count + 1)):
            raise ValueError('invalid_behavioral_rank_permutation')
        if [int(rs[item]['corrected_rank']) for item in rs_order] != list(range(1, count + 1)):
            raise ValueError('invalid_corrected_rank_permutation')
        for item_id in rb:
            if int(rs[item_id]['behavioral_rank']) != int(rb[item_id]['behavioral_rank']):
                raise ValueError('behavioral_rank_changed_in_corrected_file')
    except (KeyError, ValueError) as exc:
        return None, _error(str(exc), instance_id=instance_id)
    rb_labels = [int(rb[item]['clicked'] if dataset == 'mind' else rb[item]['is_target']) for item in rb_order]
    rs_labels = [int(rb[item]['clicked'] if dataset == 'mind' else rb[item]['is_target']) for item in rs_order]
    rb_metrics, rs_metrics = ranking_metrics(rb_labels), ranking_metrics(rs_labels)
    displacement = [abs(int(rs[item]['corrected_rank']) - int(rb[item]['behavioral_rank'])) for item in rb]
    result = {'instance_id': instance_id, 'user_id': next(iter(user_ids)), 'dataset': dataset,
              'candidate_count': count, 'positive_candidates': sum(rb_labels)}
    for key in METRIC_KEYS:
        result[f'rb_{key.lower().replace("@", "_")}'] = rb_metrics[key]
        result[f'rs_{key.lower().replace("@", "_")}'] = rs_metrics[key]
        result[f'gain_{key.lower().replace("@", "_")}'] = rs_metrics[key] - rb_metrics[key]
    gain10 = result['gain_ndcg_10']
    result.update(outcome=classify_gain(gain10, tolerance), rank_changed_candidates=sum(value > 0 for value in displacement),
                  rank_changed_proportion=sum(value > 0 for value in displacement) / count,
                  average_absolute_rank_displacement=sum(displacement) / count,
                  maximum_absolute_rank_displacement=max(displacement))
    return result, None


def aggregate(rows, invalid_count):
    counts = Counter(row['outcome'] for row in rows)
    valid = len(rows)
    denominator = valid or 1
    result = {'valid_instances_evaluated': valid, 'instances_with_missing_or_invalid_evaluation_data': invalid_count,
              'beneficial_instances': counts['beneficial'], 'beneficial_percentage': 100 * counts['beneficial'] / denominator,
              'neutral_instances': counts['neutral'], 'neutral_percentage': 100 * counts['neutral'] / denominator,
              'harmful_instances': counts['harmful'], 'harmful_percentage': 100 * counts['harmful'] / denominator}
    if not rows:
        return result
    result.update(mean_gain_ndcg_10=statistics.mean(row['gain_ndcg_10'] for row in rows),
                  median_gain_ndcg_10=statistics.median(row['gain_ndcg_10'] for row in rows),
                  mean_rb_ndcg_5=statistics.mean(row['rb_ndcg_5'] for row in rows),
                  mean_rs_ndcg_5=statistics.mean(row['rs_ndcg_5'] for row in rows),
                  mean_rb_ndcg_10=statistics.mean(row['rb_ndcg_10'] for row in rows),
                  mean_rs_ndcg_10=statistics.mean(row['rs_ndcg_10'] for row in rows),
                  mean_candidate_rank_displacement=statistics.mean(row['average_absolute_rank_displacement'] for row in rows),
                  mean_instance_rank_change_proportion=statistics.mean(row['rank_changed_proportion'] for row in rows))
    return result


def compare_dataset(dataset, rb_path, rs_path, output):
    rs_groups = _group_rs(rs_path)
    rb_groups = _selected_baseline(rb_path, dataset, set(rs_groups))
    output.mkdir(parents=True, exist_ok=True)
    results, issues = [], []
    for instance_id in sorted(set(rs_groups) | set(rb_groups)):
        result, issue = evaluate_instance(dataset, instance_id, rb_groups.get(instance_id, []), rs_groups.get(instance_id, []))
        if issue:
            issues.append(issue)
        else:
            results.append(result)
    fields = ['instance_id', 'user_id', 'dataset', 'candidate_count', 'positive_candidates'] + [
        prefix + key.lower().replace('@', '_') for key in METRIC_KEYS for prefix in ('rb_', 'rs_', 'gain_')
    ] + ['outcome', 'rank_changed_candidates', 'rank_changed_proportion', 'average_absolute_rank_displacement', 'maximum_absolute_rank_displacement']
    with (output / 'per_instance_comparison.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    with (output / 'issues.jsonl').open('w', encoding='utf-8') as stream:
        for issue in issues:
            stream.write(json.dumps(issue) + '\n')
    report = {'dataset': dataset, 'input': {'corrected_instances': len(rs_groups), 'behavioral_instances_found': len(rb_groups),
              'corrected_candidates': sum(len(rows) for rows in rs_groups.values()),
              'behavioral_candidates_found': sum(len(rows) for rows in rb_groups.values())},
              'gain_definition': 'Gain@10 = NDCG@10(Rs) - NDCG@10(Rb)', 'gain_tolerance': GAIN_TOLERANCE,
              'outcome_rule': 'gain > tolerance: beneficial; abs(gain) <= tolerance: neutral; gain < -tolerance: harmful',
              'metric_protocol': 'The existing ranking_metrics function is applied to the same candidate set and ground-truth labels for Rb and Rs.',
              'aggregate': aggregate(results, len(issues)), 'issues_written': len(issues),
              'scope_note': 'These 20-instance development-sample results verify the pipeline only and are not thesis-level generalization claims.'}
    save_json(output / 'report.json', report)
    return report


def main(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    root_report = root / 'report.json'
    if root_report.exists():
        existing = json.loads(root_report.read_text(encoding='utf-8'))
        if existing.get('status') == 'completed':
            print(f'Reusing completed ranking comparison: {root}')
            print(json.dumps(existing, indent=2))
            return 0
    mind = compare_dataset('mind', args.mind_baseline, args.mind_corrected, root / 'mind')
    amazon = compare_dataset('amazon', args.amazon_baseline, args.amazon_corrected, root / 'amazon')
    report = {'version': VERSION, 'status': 'completed', 'mind': mind, 'amazon': amazon}
    save_json(root_report, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mind-baseline', type=Path, default=Path('outputs/baseline/rb_dev.csv'))
    parser.add_argument('--amazon-baseline', type=Path, default=Path('outputs/amazon/baseline/rb_valid.csv'))
    parser.add_argument('--mind-corrected', type=Path, default=Path('outputs/semantic_correction_development/mind/rs_candidates.csv'))
    parser.add_argument('--amazon-corrected', type=Path, default=Path('outputs/semantic_correction_development/amazon/rs_candidates.csv'))
    parser.add_argument('--output', type=Path, default=Path('outputs/ranking_comparison_development'))
    args = parser.parse_args()
    raise SystemExit(main(args))
