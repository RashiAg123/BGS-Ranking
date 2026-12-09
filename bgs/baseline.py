"""Frozen item-cosine collaborative filtering using training histories only."""
import argparse
from collections import defaultdict, Counter
import csv
from functools import lru_cache
import json
import math
from pathlib import Path

from .metrics import ranking_metrics
from .preprocess import records, save_json

VERSION = 1


def run(processed, output, force=False):
    source = json.loads((processed / 'manifest.json').read_text())
    signature = {'version': VERSION, 'preprocessing': source}
    manifest = output / 'manifest.json'
    if not force and manifest.exists() and all((output / p).exists() for p in ('rb_dev.csv', 'metrics.json')):
        if json.loads(manifest.read_text()) == signature:
            print(f'Reusing baseline: {output}')
            print((output / 'metrics.json').read_text())
            return
    output.mkdir(parents=True, exist_ok=True)
    manifest.unlink(missing_ok=True)
    cutoff = min(row['timestamp'] for row in records(processed / 'dev.jsonl'))
    item_users = defaultdict(set)
    training_rows = skipped_rows = 0
    max_timestamp = None
    for row in records(processed / 'train.jsonl'):
        if row['timestamp'] >= cutoff:
            skipped_rows += 1
            continue
        training_rows += 1
        max_timestamp = max(max_timestamp or row['timestamp'], row['timestamp'])
        for nid in row['history']:
            item_users[nid].add(row['user_id'])
    if not training_rows:
        raise ValueError('No training histories strictly before dev start')
    norms = {nid: math.sqrt(len(users)) for nid, users in item_users.items()}

    @lru_cache(maxsize=300_000)
    def similarity(a, b):
        return len(item_users[a] & item_users[b]) / (norms[a] * norms[b])

    totals = Counter()
    checks = Counter()
    with (output / 'rb_dev.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['user_id', 'impression_id', 'news_id', 'behavioral_score', 'behavioral_rank', 'clicked'])
        for row in records(processed / 'dev.jsonl'):
            # Labels never enter the score function or tie-breaking rule.
            history = [nid for nid in row['history'] if nid in norms]
            checks['empty_or_unknown_histories'] += not history
            ranked = []
            for nid, label in row['candidates']:
                checks['cold_candidates'] += nid not in norms
                score = (sum(similarity(*sorted((nid, h))) for h in history) / len(history)
                         if history and nid in norms else 0.0)
                assert math.isfinite(score) and 0 <= score <= 1 + 1e-12
                ranked.append((nid, score, label))
            ranked.sort(key=lambda item: (-item[1], item[0]))
            checks['all_zero_score_impressions'] += all(score == 0 for _, score, _ in ranked)
            checks['zero_positive_impressions'] += not any(label for _, _, label in ranked)
            totals.update(ranking_metrics([label for _, _, label in ranked]))
            for rank, (nid, score, label) in enumerate(ranked, 1):
                writer.writerow([row['user_id'], row['impression_id'], nid, score, rank, label])
            checks['impressions'] += 1
            checks['candidates'] += len(ranked)
            if checks['impressions'] % 10000 == 0:
                print(f"Ranked {checks['impressions']} dev impressions", flush=True)
    report = {'metrics': {key: value / checks['impressions'] for key, value in totals.items()},
              'checks': dict(checks), 'training_history_rows': training_rows,
              'excluded_training_rows_at_or_after_dev_start': skipped_rows,
              'training_items': len(norms), 'training_user_item_edges': sum(len(v) for v in item_users.values()),
              'latest_training_history_timestamp': max_timestamp, 'dev_start': cutoff,
              'aggregation': 'Macro average across all dev impressions; zero-positive lists score 0',
              'tie_break': 'news_id ascending', 'model': 'Mean cosine similarity to known history items'}
    assert max_timestamp < cutoff
    save_json(output / 'metrics.json', report)
    save_json(manifest, signature)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, default=Path('outputs/processed'))
    parser.add_argument('--output', type=Path, default=Path('outputs/baseline'))
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    run(args.processed, args.output, args.force)
