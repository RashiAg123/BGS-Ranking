"""Behavior-only Amazon next-item ranking with sampled negatives."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random

from .metrics import ranking_metrics
from .preprocess import records, save_json

VERSION = 2


def _seed(seed, split, record):
    text = f'{seed}\0{split}\0{record["user_id"]}\0{record["product_id"]}\0{record["timestamp_ms"]}'
    return int.from_bytes(hashlib.sha256(text.encode('utf-8')).digest()[:8], 'big')


def _evaluate(processed, split, source_splits, output_csv, negative_count, seed):
    evaluation_rows = list(records(processed / f'{split}.jsonl'))
    if not evaluation_rows:
        raise ValueError(f'No {split} records available after subset selection')
    source_rows = []
    for source_split in source_splits:
        source_rows.extend(records(processed / f'{source_split}.jsonl'))
    # A source event may enter the model only after its own timestamp has passed.
    source_rows.sort(key=lambda value: (value['timestamp_ms'], value['user_id'], value['product_id']))
    evaluation_rows.sort(key=lambda value: (value['timestamp_ms'], value['user_id'], value['product_id']))
    item_users = defaultdict(set)
    catalog, catalog_set = [], set()
    source_index = 0
    totals, checks = Counter(), Counter()
    with output_csv.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['split', 'user_id', 'timestamp_ms', 'target_product_id', 'candidate_product_id', 'behavioral_score', 'behavioral_rank', 'is_target'])
        for index, row in enumerate(evaluation_rows, 1):
            while source_index < len(source_rows) and source_rows[source_index]['timestamp_ms'] < row['timestamp_ms']:
                source = source_rows[source_index]
                item_users[source['product_id']].add(source['user_id'])
                if source['product_id'] not in catalog_set:
                    catalog_set.add(source['product_id'])
                    catalog.append(source['product_id'])
                source_index += 1
            history = [item for item in row['history'] if item in item_users]
            seen = set(row['history']) | {row['product_id']}
            rng = random.Random(_seed(seed, split, row))
            negatives = set()
            target_size = min(negative_count, max(0, len(catalog) - len(seen)))
            attempts = 0
            while len(negatives) < target_size and attempts < target_size * 50 + 100:
                choice = catalog[rng.randrange(len(catalog))]
                if choice not in seen:
                    negatives.add(choice)
                attempts += 1
            if len(negatives) < target_size:
                for choice in catalog:
                    if choice not in seen:
                        negatives.add(choice)
                        if len(negatives) == target_size:
                            break
            candidates = list(negatives) + [row['product_id']]
            ranked = []
            for candidate in candidates:
                score = (sum(len(item_users[candidate] & item_users[item]) /
                             math.sqrt(len(item_users[candidate]) * len(item_users[item]))
                             for item in history) / len(history)
                         if candidate in item_users and history else 0.0)
                assert math.isfinite(score) and 0 <= score <= 1 + 1e-12
                ranked.append((candidate, score, int(candidate == row['product_id'])))
            ranked.sort(key=lambda value: (-value[1], value[0]))
            labels = [label for _, _, label in ranked]
            totals.update(ranking_metrics(labels))
            checks['evaluations'] += 1
            checks['candidates'] += len(ranked)
            checks['cold_targets'] += row['product_id'] not in item_users
            checks['unknown_or_empty_histories'] += not history
            checks['all_zero_score_evaluations'] += all(score == 0 for _, score, _ in ranked)
            for rank, (candidate, score, label) in enumerate(ranked, 1):
                writer.writerow([split, row['user_id'], row['timestamp_ms'], row['product_id'], candidate, score, rank, label])
            if index % 10000 == 0:
                print(f'Ranked {index} {split} interactions', flush=True)
    return {'metrics': {key: value / checks['evaluations'] for key, value in totals.items()},
            'checks': dict(checks),
            'fit': {'source_events_total': len(source_rows),
                    'source_events_used_before_last_evaluation': source_index,
                    'products_seen_before_last_evaluation': len(catalog),
                    'user_item_edges_before_last_evaluation': sum(len(v) for v in item_users.values()),
                    'time_rule': 'Each evaluation uses source events strictly earlier than its own timestamp'},
            'evaluation_timestamp_range_ms': [evaluation_rows[0]['timestamp_ms'], evaluation_rows[-1]['timestamp_ms']]}


def run(processed, output, negative_count=99, seed=42, force=False):
    if negative_count < 1:
        raise ValueError('--negative-count must be positive')
    source = json.loads((processed / 'manifest.json').read_text(encoding='utf-8'))
    signature = {'version': VERSION, 'preprocessing': source, 'negative_count': negative_count, 'seed': seed}
    manifest = output / 'manifest.json'
    needed = ['rb_valid.csv', 'rb_test.csv', 'report.json']
    if not force and manifest.exists() and all((output / name).exists() for name in needed):
        if json.loads(manifest.read_text(encoding='utf-8')) == signature:
            print(f'Reusing Amazon baseline: {output}')
            print((output / 'report.json').read_text(encoding='utf-8'))
            return
    output.mkdir(parents=True, exist_ok=True)
    manifest.unlink(missing_ok=True)
    valid = _evaluate(processed, 'valid', ('train',), output / 'rb_valid.csv', negative_count, seed)
    test = _evaluate(processed, 'test', ('train', 'valid'), output / 'rb_test.csv', negative_count, seed)
    report = {
        'protocol': {
            'type': 'Chronological next-item evaluation with one positive target and uniformly sampled negatives',
            'negative_count_requested': negative_count,
            'random_seed': seed,
            'candidate_construction': 'Each event contains its held-out target plus up to N distinct catalog products sampled uniformly without replacement. Products in that event history and the target are excluded from negatives.',
            'ranking': 'Mean cosine similarity between the candidate and known products in the event history; ties use product ID ascending.',
            'validation_model': 'Target interactions from train strictly before each validation event timestamp.',
            'test_model': 'Target interactions from train and validation strictly before each test event timestamp.',
            'limitation': 'Metrics use sampled candidate sets and are not directly comparable with MIND impression-ranking metrics or full-catalog rankings.'},
        'validation': valid, 'test': test}
    save_json(output / 'report.json', report)
    save_json(manifest, signature)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, default=Path('outputs/amazon/processed'))
    parser.add_argument('--output', type=Path, default=Path('outputs/amazon/baseline'))
    parser.add_argument('--negative-count', type=int, default=99)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    run(args.processed, args.output, args.negative_count, args.seed, args.force)
