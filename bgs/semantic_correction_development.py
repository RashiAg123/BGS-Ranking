"""Step 4: bounded semantic correction for the existing 20-instance samples."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import time

from .semantic import MODEL_NAME, NORMALIZE_EMBEDDINGS, load_model, require_runtime, save_json
from .semantic_development import (DEFAULT_BATCH_SIZE, MAX_INTERNAL_MINUTES, TEXT_LIMIT,
                                   collect_amazon_text, collect_mind_text)

VERSION = 1
BEHAVIORAL_WEIGHT = 0.8
SEMANTIC_WEIGHT = 0.2


def jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def load_embedding_cache(folder):
    np, *_ = require_runtime()
    mapping = {row['id']: row['embedding_index'] for row in jsonl(Path(folder) / 'item_ids.jsonl')}
    return mapping, np.load(Path(folder) / 'item_embeddings.npy', mmap_mode='r')


def load_user_cache(folder):
    np, *_ = require_runtime()
    rows = list(jsonl(Path(folder) / 'instance_ids.jsonl'))
    vectors = np.load(Path(folder) / 'user_embeddings.npy', mmap_mode='r')
    if len(rows) != len(vectors):
        raise ValueError(f'User mapping does not match vector rows in {folder}')
    return rows, vectors


def mind_candidates(baseline, selected):
    grouped = defaultdict(list)
    with Path(baseline).open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['impression_id'] in selected:
                grouped[row['impression_id']].append(row)
    return grouped


def amazon_candidates(baseline, selected):
    grouped = defaultdict(list)
    with Path(baseline).open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            key = (row['user_id'], int(row['timestamp_ms']))
            if key in selected:
                grouped[key].append(row)
    return grouped


def encode_missing(text_by_id, existing_ids, output, encoder, deadline, batch_size):
    """Encode only candidate IDs not already present in the Step 3 history cache."""
    np, *_ = require_runtime()
    usable = [(item_id, text) for item_id, text in sorted(text_by_id.items())
              if item_id not in existing_ids and text]
    ids, batches, deadline_reached = [], [], False
    for start in range(0, len(usable), batch_size):
        if time.monotonic() >= deadline:
            deadline_reached = True
            break
        batch = usable[start:start + batch_size]
        batches.append(encoder.encode([text for _, text in batch], batch_size=batch_size,
                                      normalize_embeddings=NORMALIZE_EMBEDDINGS,
                                      show_progress_bar=False, convert_to_numpy=True).astype('float32', copy=False))
        ids.extend(item_id for item_id, _ in batch)
    vectors = np.concatenate(batches, axis=0) if batches else np.empty((0, 384), dtype='float32')
    np.save(output / 'candidate_embeddings.npy', vectors)
    with (output / 'candidate_embedding_ids.jsonl').open('w', encoding='utf-8') as stream:
        for index, item_id in enumerate(ids):
            stream.write(json.dumps({'id': item_id, 'embedding_index': index}) + '\n')
    missing_text = sorted(item_id for item_id, text in text_by_id.items() if not text)
    with (output / 'missing_candidate_text_ids.jsonl').open('w', encoding='utf-8') as stream:
        for item_id in missing_text:
            stream.write(json.dumps({'id': item_id, 'reason': 'missing_or_empty_text'}) + '\n')
    return ({item_id: vectors[index] for index, item_id in enumerate(ids)},
            {'candidate_ids_requested': len(text_by_id), 'candidate_ids_reused_from_step3': len(set(text_by_id) & set(existing_ids)),
             'candidate_embeddings_generated': len(ids), 'candidate_ids_missing_or_empty_text': len(missing_text),
             'deadline_reached_during_embedding': deadline_reached})


def normalized(values):
    finite = [value for value in values if value is not None]
    if not finite:
        return [0.0] * len(values), 'no_available_scores'
    low, high = min(finite), max(finite)
    if high == low:
        return [0.0 if value is not None else 0.0 for value in values], 'constant_scores_zeroed'
    return [(value - low) / (high - low) if value is not None else 0.0 for value in values], 'min_max'


def correct(grouped, user_vectors, candidate_vectors, output_csv, dataset, deadline):
    """Create Rs with per-instance min-max normalisation and stable Rb tie handling."""
    checks = Counter()
    fieldnames = ['recommendation_instance_id', 'user_id', 'candidate_item_id', 'behavioral_score',
                  'behavioral_rank', 'semantic_score', 'semantic_score_available', 'normalized_behavioral_score',
                  'normalized_semantic_score', 'corrected_score', 'corrected_rank', 'absolute_rank_displacement',
                  'position_changed']
    timed_out = False
    with Path(output_csv).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for key, rows in grouped.items():
            if time.monotonic() >= deadline:
                timed_out = True
                break
            user_vector = user_vectors.get(key)
            user_is_zero = user_vector is None or not float((user_vector * user_vector).sum())
            behavioral = [float(row['behavioral_score']) for row in rows]
            semantic = []
            for row in rows:
                item_id = row['news_id'] if dataset == 'mind' else row['candidate_product_id']
                vector = candidate_vectors.get(item_id)
                if user_is_zero:
                    semantic.append(None)
                    checks['semantic_unavailable_zero_user_vector'] += 1
                elif vector is None:
                    semantic.append(None)
                    checks['semantic_unavailable_missing_candidate_embedding'] += 1
                else:
                    semantic.append(float(user_vector @ vector))
                    checks['semantic_scores_available'] += 1
            norm_behavioral, behavioral_method = normalized(behavioral)
            norm_semantic, semantic_method = normalized(semantic)
            checks[f'behavioral_normalization_{behavioral_method}'] += 1
            checks[f'semantic_normalization_{semantic_method}'] += 1
            fused = [BEHAVIORAL_WEIGHT * b + SEMANTIC_WEIGHT * s for b, s in zip(norm_behavioral, norm_semantic)]
            # Original behavioural rank is the secondary key, preserving Rb order for fused-score ties.
            order = sorted(range(len(rows)), key=lambda index: (-fused[index], int(rows[index]['behavioral_rank'])))
            corrected_ranks = {index: rank for rank, index in enumerate(order, 1)}
            checks['instances_processed'] += 1
            checks['candidates_processed'] += len(rows)
            for index, row in enumerate(rows):
                item_id = row['news_id'] if dataset == 'mind' else row['candidate_product_id']
                old_rank = int(row['behavioral_rank'])
                new_rank = corrected_ranks[index]
                instance_id = row['impression_id'] if dataset == 'mind' else f'{row["user_id"]}:{row["timestamp_ms"]}'
                writer.writerow({'recommendation_instance_id': instance_id, 'user_id': row['user_id'],
                                 'candidate_item_id': item_id, 'behavioral_score': row['behavioral_score'],
                                 'behavioral_rank': old_rank,
                                 'semantic_score': '' if semantic[index] is None else semantic[index],
                                 'semantic_score_available': semantic[index] is not None,
                                 'normalized_behavioral_score': norm_behavioral[index],
                                 'normalized_semantic_score': norm_semantic[index], 'corrected_score': fused[index],
                                 'corrected_rank': new_rank, 'absolute_rank_displacement': abs(new_rank - old_rank),
                                 'position_changed': new_rank != old_rank})
                checks['positions_changed'] += new_rank != old_rank
    checks['deadline_reached_during_ranking'] = timed_out
    return dict(checks)


def run_one(dataset, grouped, user_rows, user_matrix, history_mapping, history_vectors, text_loader, output,
            encoder, deadline, batch_size):
    output.mkdir(parents=True, exist_ok=True)
    required = {row['news_id'] if dataset == 'mind' else row['candidate_product_id']
                for rows in grouped.values() for row in rows}
    text_by_id, collection = text_loader(required)
    generated, embedding_report = encode_missing(text_by_id, history_mapping, output, encoder, deadline, batch_size)
    candidate_vectors = dict(generated)
    candidate_vectors.update({item_id: history_vectors[index] for item_id, index in history_mapping.items() if item_id in required})
    if dataset == 'mind':
        users = {row['impression_id']: user_matrix[row['embedding_index']] for row in user_rows}
    else:
        users = {(row['user_id'], int(row['timestamp_ms'])): user_matrix[row['embedding_index']] for row in user_rows}
    ranking_report = correct(grouped, users, candidate_vectors, output / 'rs_candidates.csv', dataset, deadline)
    report = {'dataset': dataset, 'configuration': {'behavioral_weight': BEHAVIORAL_WEIGHT, 'semantic_weight': SEMANTIC_WEIGHT,
              'normalization': 'Min-max separately within each recommendation instance. Constant or unavailable score sets receive normalized value 0.',
              'tie_break': 'Corrected-score descending, then original behavioral rank ascending.'},
              'input': {'sampled_instances': len(user_rows), 'baseline_instances_found': len(grouped),
                        'baseline_candidates_found': sum(len(rows) for rows in grouped.values())},
              'candidate_text_collection': collection, 'candidate_embeddings': embedding_report,
              'semantic_correction': ranking_report,
              'leakage_rule': 'Only existing Step 3 history-based user vectors are used. Candidate IDs are used only to obtain candidate text/embeddings. Labels and targets are not used to calculate scores or ranks.'}
    save_json(output / 'report.json', report)
    return report


def main(args):
    started = time.monotonic()
    deadline_minutes = min(args.deadline_minutes, MAX_INTERNAL_MINUTES)
    deadline = started + deadline_minutes * 60
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    existing = root / 'report.json'
    if existing.exists():
        old = json.loads(existing.read_text(encoding='utf-8'))
        if old.get('status') == 'completed':
            print(f'Reusing completed semantic correction: {root}')
            print(json.dumps(old, indent=2))
            return 0
    try:
        _, encoder = load_model(args.model_cache, local_files_only=True)
    except Exception as exc:
        report = {'status': 'blocked_model_not_available_locally', 'error': f'{type(exc).__name__}: {exc}'}
        save_json(root / 'report.json', report)
        print(json.dumps(report, indent=2))
        return 2
    mind_history_mapping, mind_history_vectors = load_embedding_cache(args.semantic / 'mind')
    mind_user_rows, mind_user_vectors = load_user_cache(args.semantic / 'mind')
    mind_groups = mind_candidates(args.mind_baseline, {row['impression_id'] for row in mind_user_rows})
    mind = run_one('mind', mind_groups, mind_user_rows, mind_user_vectors, mind_history_mapping, mind_history_vectors,
                   lambda ids: collect_mind_text(args.mind_processed / 'news.jsonl', ids), root / 'mind', encoder, deadline, args.batch_size)
    amazon_history_mapping, amazon_history_vectors = load_embedding_cache(args.semantic / 'amazon')
    amazon_user_rows, amazon_user_vectors = load_user_cache(args.semantic / 'amazon')
    amazon_selected = {(row['user_id'], int(row['timestamp_ms'])) for row in amazon_user_rows}
    amazon_groups = amazon_candidates(args.amazon_baseline, amazon_selected)
    amazon = run_one('amazon', amazon_groups, amazon_user_rows, amazon_user_vectors, amazon_history_mapping, amazon_history_vectors,
                     lambda ids: collect_amazon_text(args.metadata, ids), root / 'amazon', encoder, deadline, args.batch_size)
    report = {'version': VERSION, 'status': 'completed', 'elapsed_seconds': time.monotonic() - started,
              'model': MODEL_NAME, 'model_loaded_from_cache_only': True, 'deadline_minutes': deadline_minutes,
              'mind': mind, 'amazon': amazon}
    if mind['candidate_embeddings']['deadline_reached_during_embedding'] or amazon['candidate_embeddings']['deadline_reached_during_embedding'] or mind['semantic_correction']['deadline_reached_during_ranking'] or amazon['semantic_correction']['deadline_reached_during_ranking']:
        report['status'] = 'deadline_reached_partial'
    save_json(root / 'report.json', report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic', type=Path, default=Path('outputs/semantic_development'))
    parser.add_argument('--mind-baseline', type=Path, default=Path('outputs/baseline/rb_dev.csv'))
    parser.add_argument('--amazon-baseline', type=Path, default=Path('outputs/amazon/baseline/rb_valid.csv'))
    parser.add_argument('--mind-processed', type=Path, default=Path('outputs/processed'))
    parser.add_argument('--metadata', type=Path, default=Path('data/Amazon/meta_Electronics.jsonl'))
    parser.add_argument('--model-cache', type=Path, default=Path('outputs/semantic/model_cache'))
    parser.add_argument('--output', type=Path, default=Path('outputs/semantic_correction_development'))
    parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument('--deadline-minutes', type=int, default=18)
    args = parser.parse_args()
    if args.batch_size < 1 or args.deadline_minutes < 1:
        parser.error('--batch-size and --deadline-minutes must be positive')
    raise SystemExit(main(args))
