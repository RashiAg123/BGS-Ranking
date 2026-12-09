"""Leakage-safe laptop-scale experiment completing predictor, gate, and evaluation.

This module never modifies Steps 1--9 development artifacts.  It selects fixed,
user-disjoint train/validation/test samples, reuses their saved Rb candidate sets,
creates Rs, trains simple benefit predictors, selects a model on validation data,
and evaluates the frozen gate once on the held-out test users.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics as st
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .benefit_dataset_development import features as make_features
from .metrics import ranking_metrics
from .semantic import MODEL_NAME, join_text, load_model, read_mapping


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'main_experiment'
SEED = 42
TOLERANCE = 1e-12
FEATURE_COLUMNS = (
    'behavioral_mean behavioral_maximum behavioral_minimum behavioral_variance '
    'behavioral_margin semantic_mean semantic_maximum semantic_minimum '
    'semantic_variance semantic_margin behavioral_top_score history_length '
    'candidate_count mean_absolute_displacement maximum_displacement '
    'changed_positions changed_percentage top_5_overlap top_10_overlap '
    'score_difference score_correlation_defined score_correlation'
).split()


def records(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if not rows and fields is None:
        raise ValueError(f'Cannot infer columns for empty file: {path}')
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def instance_key(row, dataset):
    return str(row['impression_id']) if dataset == 'mind' else f"{row['user_id']}:{row['timestamp_ms']}"


def fixed_partition(users, total, seed):
    if total < 50 or total % 5:
        raise ValueError('--instances must be at least 50 and divisible by 5')
    ordered = sorted(set(users))
    rng = random.Random(seed)
    rng.shuffle(ordered)
    selected = ordered[:total]
    if len(selected) != total:
        raise ValueError(f'Only {len(selected)} eligible users, requested {total}')
    n_train = total * 3 // 5
    n_valid = total // 5
    parts = {'train': selected[:n_train],
             'validation': selected[n_train:n_train + n_valid],
             'test': selected[n_train + n_valid:]}
    assert not (set(parts['train']) & set(parts['validation']) or
                set(parts['train']) & set(parts['test']) or
                set(parts['validation']) & set(parts['test']))
    return parts


def select_instances(dataset, total, seed):
    if dataset == 'mind':
        first = {}
        for row in records(ROOT / 'outputs/processed/dev.jsonl'):
            first.setdefault(row['user_id'], row)
        parts = fixed_partition(first, total, seed)
        return {split: [first[user] | {'experiment_split': split} for user in users]
                for split, users in parts.items()}
    valid = {}
    test = {}
    for row in records(ROOT / 'outputs/amazon/processed/valid.jsonl'):
        valid.setdefault(row['user_id'], row)
    for row in records(ROOT / 'outputs/amazon/processed/test.jsonl'):
        test.setdefault(row['user_id'], row)
    parts = fixed_partition(set(valid) & set(test), total, seed)
    return {
        'train': [valid[user] | {'experiment_split': 'train', 'source_split': 'valid'} for user in parts['train']],
        'validation': [valid[user] | {'experiment_split': 'validation', 'source_split': 'valid'} for user in parts['validation']],
        'test': [test[user] | {'experiment_split': 'test', 'source_split': 'test'} for user in parts['test']],
    }


def load_rankings(dataset, selected):
    wanted = {instance_key(row, dataset): row for rows in selected.values() for row in rows}
    groups = defaultdict(list)
    paths = [ROOT / 'outputs/baseline/rb_dev.csv'] if dataset == 'mind' else [
        ROOT / 'outputs/amazon/baseline/rb_valid.csv', ROOT / 'outputs/amazon/baseline/rb_test.csv']
    for path in paths:
        with path.open(encoding='utf-8', newline='') as stream:
            for raw in csv.DictReader(stream):
                key = str(raw['impression_id']) if dataset == 'mind' else f"{raw['user_id']}:{raw['timestamp_ms']}"
                if key not in wanted:
                    continue
                if dataset == 'mind':
                    groups[key].append({'candidate_item_id': raw['news_id'],
                                        'behavioral_score': float(raw['behavioral_score']),
                                        'behavioral_rank': int(raw['behavioral_rank']),
                                        'label': int(raw['clicked'])})
                else:
                    expected_source = wanted[key]['source_split']
                    if raw['split'] != expected_source:
                        continue
                    groups[key].append({'candidate_item_id': raw['candidate_product_id'],
                                        'behavioral_score': float(raw['behavioral_score']),
                                        'behavioral_rank': int(raw['behavioral_rank']),
                                        'label': int(raw['is_target'])})
    if set(groups) != set(wanted):
        missing = sorted(set(wanted) - set(groups))
        raise ValueError(f'Missing saved Rb groups: {missing[:10]}')
    for key, rows in groups.items():
        rows.sort(key=lambda row: row['behavioral_rank'])
        if [row['behavioral_rank'] for row in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f'Invalid Rb ranks: {key}')
        expected = {str(item): int(label) for item, label in wanted[key].get('candidates', [])}
        if dataset == 'mind' and ({r['candidate_item_id']: r['label'] for r in rows} != expected):
            raise ValueError(f'MIND labels/candidates differ from processed impression: {key}')
        if dataset == 'amazon' and sum(r['label'] for r in rows) != 1:
            raise ValueError(f'Amazon instance does not contain exactly one target: {key}')
    return wanted, groups


def prior_vectors(dataset):
    result = {}
    sources = [
        (ROOT / f'outputs/semantic_development/{dataset}/item_ids.jsonl',
         ROOT / f'outputs/semantic_development/{dataset}/item_embeddings.npy'),
        (ROOT / f'outputs/semantic_correction_development/{dataset}/candidate_embedding_ids.jsonl',
         ROOT / f'outputs/semantic_correction_development/{dataset}/candidate_embeddings.npy'),
    ]
    for ids_path, vectors_path in sources:
        if not ids_path.exists() or not vectors_path.exists():
            continue
        mapping = read_mapping(ids_path)
        vectors = np.load(vectors_path, mmap_mode='r')
        for item_id, index in mapping.items():
            result.setdefault(item_id, np.asarray(vectors[index], dtype='float32'))
    return result


def collect_text(dataset, required, already_known):
    needed = set(required) - set(already_known)
    texts = {}
    scanned = 0
    if dataset == 'mind':
        for row in records(ROOT / 'outputs/processed/news.jsonl'):
            scanned += 1
            item = row['news_id']
            if item in needed:
                texts[item] = join_text([('title', row.get('title')), ('abstract', row.get('abstract'))])
                if len(texts) == len(needed):
                    break
    else:
        with (ROOT / 'data/Amazon/meta_Electronics.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                scanned += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                item = row.get('parent_asin')
                if item in needed:
                    texts[item] = join_text([('title', row.get('title')),
                                             ('description', row.get('description')),
                                             ('features', row.get('features')),
                                             ('categories', row.get('categories')),
                                             ('store', row.get('store'))])
                    if len(texts) == len(needed):
                        break
    missing = sorted(needed - set(texts))
    empty = sorted(item for item, text in texts.items() if not text)
    return texts, missing, empty, scanned


def build_embeddings(dataset, required, output, batch_size):
    ids_path = output / 'item_ids.jsonl'
    vectors_path = output / 'item_embeddings.npy'
    manifest_path = output / 'embedding_manifest.json'
    required = sorted(set(required))
    if manifest_path.exists() and ids_path.exists() and vectors_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        mapping = read_mapping(ids_path)
        vectors = np.load(vectors_path, mmap_mode='r')
        if manifest.get('required_ids') == required and len(mapping) == len(required) == len(vectors):
            return mapping, vectors, manifest | {'cache_reused': True}

    reused = prior_vectors(dataset)
    texts, missing, empty, scanned = collect_text(dataset, required, reused)
    if missing or empty:
        write_json(output / 'missing_or_empty_text.json', {'missing': missing, 'empty': empty})
        raise ValueError(f'{dataset}: missing metadata={len(missing)}, empty text={len(empty)}')
    to_encode = sorted(set(required) - set(reused))
    encoded = np.empty((0, 384), dtype='float32')
    if to_encode:
        _, model = load_model(ROOT / 'outputs/semantic/model_cache', local_files_only=True)
        encoded = model.encode([texts[item] for item in to_encode], batch_size=batch_size,
                               normalize_embeddings=True, show_progress_bar=False,
                               convert_to_numpy=True).astype('float32', copy=False)
    by_id = {item: reused[item] for item in required if item in reused}
    by_id.update({item: encoded[index] for index, item in enumerate(to_encode)})
    if set(by_id) != set(required):
        raise ValueError('Embedding construction did not cover all required IDs')
    matrix = np.stack([by_id[item] for item in required]).astype('float32')
    np.save(vectors_path, matrix)
    with ids_path.open('w', encoding='utf-8') as stream:
        for index, item in enumerate(required):
            stream.write(json.dumps({'id': item, 'embedding_index': index}) + '\n')
    manifest = {'model': MODEL_NAME, 'dimension': int(matrix.shape[1]),
                'required_ids': required, 'items': len(required),
                'reused_prior_vectors': len(required) - len(to_encode),
                'newly_encoded_vectors': len(to_encode), 'metadata_lines_scanned': scanned,
                'missing_metadata': len(missing), 'empty_text': len(empty),
                'cache_reused': False}
    write_json(manifest_path, manifest)
    return {item: index for index, item in enumerate(required)}, np.load(vectors_path, mmap_mode='r'), manifest


def minmax(values):
    low, high = min(values), max(values)
    if high - low <= TOLERANCE:
        return [0.0] * len(values)
    return [(value - low) / (high - low) for value in values]


def classify(gain):
    return 'beneficial' if gain > TOLERANCE else 'harmful' if gain < -TOLERANCE else 'neutral'


def corrected_rows(dataset, wanted, groups, mapping, vectors):
    corrected = {}
    per_instance = {}
    for key, source in wanted.items():
        history_indices = [mapping[item] for item in source['history'] if item in mapping]
        if len(history_indices) != len(source['history']):
            raise ValueError(f'History embedding missing in {key}')
        rows = groups[key]
        if history_indices:
            user = np.asarray(vectors[history_indices], dtype='float32').mean(axis=0)
            norm = float(np.linalg.norm(user))
            if norm:
                user /= norm
                semantic = [float(np.dot(user, vectors[mapping[row['candidate_item_id']]])) for row in rows]
            else:
                semantic = [0.0] * len(rows)
        else:
            # An empty pre-event history contains no semantic evidence.  Zero is
            # explicit and neutral; no target or future item is used as a fallback.
            semantic = [0.0] * len(rows)
        bnorm = minmax([row['behavioral_score'] for row in rows])
        snorm = minmax(semantic)
        work = []
        for row, semantic_score, nb, ns in zip(rows, semantic, bnorm, snorm):
            work.append(row | {'recommendation_instance_id': key,
                               'user_id': source['user_id'],
                               'semantic_score': semantic_score,
                               'semantic_score_available': 'True',
                               'normalized_behavioral_score': nb,
                               'normalized_semantic_score': ns,
                               'corrected_score': 0.8 * nb + 0.2 * ns})
        order = sorted(range(len(work)), key=lambda index: (-work[index]['corrected_score'],
                                                            work[index]['behavioral_rank']))
        ranks = {index: rank for rank, index in enumerate(order, 1)}
        for index, row in enumerate(work):
            row['corrected_rank'] = ranks[index]
            row['absolute_rank_displacement'] = abs(row['behavioral_rank'] - ranks[index])
            row['position_changed'] = ranks[index] != row['behavioral_rank']
        corrected[key] = work
        rb_labels = [row['label'] for row in sorted(work, key=lambda r: r['behavioral_rank'])]
        rs_labels = [row['label'] for row in sorted(work, key=lambda r: r['corrected_rank'])]
        rbm, rsm = ranking_metrics(rb_labels), ranking_metrics(rs_labels)
        gain = rsm['NDCG@10'] - rbm['NDCG@10']
        per_instance[key] = {'instance_id': key, 'user_id': source['user_id'],
                             'experiment_split': source['experiment_split'],
                             'dataset': dataset, 'candidate_count': len(work),
                             **{'rb_' + name: value for name, value in rbm.items()},
                             **{'rs_' + name: value for name, value in rsm.items()},
                             'gain_ndcg_10': gain, 'outcome': classify(gain)}
    return corrected, per_instance


def make_dataset(wanted, corrected, comparison):
    rows = []
    labels = []
    for key, source in wanted.items():
        values = make_features([{name: str(value) for name, value in row.items()}
                                for row in corrected[key]], len(source['history']))
        inputs = {name: values[name] for name in FEATURE_COLUMNS}
        if not all(math.isfinite(value) for value in inputs.values()):
            raise ValueError(f'Nonfinite predictor input: {key}')
        gain = comparison[key]['gain_ndcg_10']
        rows.append({'instance_id': key, 'user_id': source['user_id'],
                     'experiment_split': source['experiment_split'], **inputs})
        labels.append({'instance_id': key, 'benefit': int(gain > TOLERANCE),
                       'gain_ndcg_10': gain, 'outcome': classify(gain),
                       'harm': int(gain < -TOLERANCE)})
    return rows, labels


def metric_report(y, probabilities):
    predicted = (probabilities > 0.5).astype(int)
    result = {'precision': precision_score(y, predicted, zero_division=0),
              'recall': recall_score(y, predicted, zero_division=0),
              'f1': f1_score(y, predicted, zero_division=0),
              'brier': brier_score_loss(y, probabilities)}
    if len(set(y)) == 2:
        result['roc_auc'] = roc_auc_score(y, probabilities)
        result['pr_auc'] = average_precision_score(y, probabilities)
    else:
        result['roc_auc'] = None
        result['pr_auc'] = None
    return {name: (float(value) if value is not None else None) for name, value in result.items()}


def train_predictors(dataset, rows, labels, output):
    label_by_id = {row['instance_id']: row for row in labels}
    split_rows = {split: [row for row in rows if row['experiment_split'] == split]
                  for split in ('train', 'validation', 'test')}
    arrays = {}
    for split, part in split_rows.items():
        X = np.asarray([[float(row[name]) for name in FEATURE_COLUMNS] for row in part], dtype='float64')
        y = np.asarray([int(label_by_id[row['instance_id']]['benefit']) for row in part], dtype='int64')
        arrays[split] = (part, X, y)
    if len(set(arrays['train'][2])) != 2:
        raise ValueError(f'{dataset}: training data contains only one benefit class')
    models = {
        'logistic_regression': make_pipeline(StandardScaler(), LogisticRegression(
            class_weight='balanced', random_state=SEED, max_iter=2000)),
        'random_forest': RandomForestClassifier(n_estimators=200, max_depth=6,
            min_samples_leaf=3, class_weight='balanced', random_state=SEED, n_jobs=1),
    }
    validation = {}
    prediction_rows = []
    for name, model in models.items():
        model.fit(arrays['train'][1], arrays['train'][2])
        path = output / f'{name}.joblib'
        joblib.dump(model, path)
        for split in ('validation', 'test'):
            probabilities = model.predict_proba(arrays[split][1])[:, list(model.classes_).index(1)]
            if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
                raise ValueError('Invalid predicted probabilities')
            if split == 'validation':
                validation[name] = metric_report(arrays[split][2], probabilities)
            for row, probability in zip(arrays[split][0], probabilities):
                prediction_rows.append({'instance_id': row['instance_id'], 'user_id': row['user_id'],
                                        'experiment_split': split, 'model': name,
                                        'benefit_probability': float(probability),
                                        'predicted_benefit': int(probability > 0.5)})
    eligible = [name for name in models if validation[name]['pr_auc'] is not None]
    if not eligible:
        raise ValueError('Validation data has one class, so model selection is invalid')
    selected = max(eligible, key=lambda name: (validation[name]['pr_auc'],
                                                validation[name]['roc_auc'], name))
    selected_test = [row for row in prediction_rows
                     if row['model'] == selected and row['experiment_split'] == 'test']
    test_y = arrays['test'][2]
    test_p = np.asarray([row['benefit_probability'] for row in selected_test])
    report = {'selection_rule': 'Highest validation PR-AUC; ROC-AUC then model name break ties',
              'selected_model': selected, 'threshold': 0.5,
              'features': FEATURE_COLUMNS, 'sizes': {split: len(part[0]) for split, part in arrays.items()},
              'class_counts': {split: dict(Counter(map(int, part[2]))) for split, part in arrays.items()},
              'validation_metrics': validation,
              'held_out_test_metrics_selected_model': metric_report(test_y, test_p),
              'test_metrics_used_for_model_selection': False}
    write_csv(output / 'predictor_predictions.csv', prediction_rows)
    write_json(output / 'predictor_report.json', report)
    return selected, {row['instance_id']: row['benefit_probability'] for row in selected_test}, report


def final_evaluation(dataset, wanted, corrected, comparison, probabilities, output):
    results = []
    final_ranks = []
    for key, source in wanted.items():
        if source['experiment_split'] != 'test':
            continue
        probability = probabilities[key]
        accept = probability > 0.5
        rows = corrected[key]
        ranking_name = 'corrected_rank' if accept else 'behavioral_rank'
        rf_order = sorted(rows, key=lambda row: row[ranking_name])
        rf_metrics = ranking_metrics([row['label'] for row in rf_order])
        base = comparison[key]
        semantic_gain = base['rs_NDCG@10'] - base['rb_NDCG@10']
        gated_gain = rf_metrics['NDCG@10'] - base['rb_NDCG@10']
        result = base | {**{'rf_' + name: value for name, value in rf_metrics.items()},
                         'predicted_benefit_probability': probability,
                         'gate_decision': 'apply_semantic_correction' if accept else 'keep_behavioral_ranking',
                         'selected_ranking': 'Rs' if accept else 'Rb',
                         'gain_semantic_ndcg_10': semantic_gain,
                         'gain_gated_ndcg_10': gated_gain,
                         'semantic_outcome': classify(semantic_gain),
                         'gated_outcome': classify(gated_gain),
                         'harm_semantic': int(semantic_gain < -TOLERANCE),
                         'harm_gated': int(gated_gain < -TOLERANCE)}
        results.append(result)
        for rank, row in enumerate(rf_order, 1):
            final_ranks.append({'instance_id': key, 'user_id': source['user_id'],
                                'candidate_item_id': row['candidate_item_id'],
                                'final_rank': rank, 'selected_ranking': result['selected_ranking'],
                                'label': row['label']})
        expected = sorted(rows, key=lambda row: row['corrected_rank'] if accept else row['behavioral_rank'])
        assert [r['candidate_item_id'] for r in rf_order] == [r['candidate_item_id'] for r in expected]
    metric_names = ('Recall@5', 'Recall@10', 'MRR@5', 'MRR@10', 'NDCG@5', 'NDCG@10')
    aggregate = {'dataset': dataset, 'test_instances': len(results),
                 'ranking_metrics': {ranking: {name: st.mean(row[f'{ranking}_{name}'] for row in results)
                                               for name in metric_names}
                                     for ranking in ('rb', 'rs', 'rf')},
                 'mean_semantic_gain_ndcg_10': st.mean(row['gain_semantic_ndcg_10'] for row in results),
                 'mean_gated_gain_ndcg_10': st.mean(row['gain_gated_ndcg_10'] for row in results),
                 'median_semantic_gain_ndcg_10': st.median(row['gain_semantic_ndcg_10'] for row in results),
                 'median_gated_gain_ndcg_10': st.median(row['gain_gated_ndcg_10'] for row in results),
                 'semantic_outcomes': dict(Counter(row['semantic_outcome'] for row in results)),
                 'gated_outcomes': dict(Counter(row['gated_outcome'] for row in results)),
                 'semantic_harm_rate': st.mean(row['harm_semantic'] for row in results),
                 'gated_harm_rate': st.mean(row['harm_gated'] for row in results),
                 'semantic_corrections_accepted': sum(row['selected_ranking'] == 'Rs' for row in results),
                 'behavioral_rankings_retained': sum(row['selected_ranking'] == 'Rb' for row in results)}
    aggregate['gate_acceptance_percentage'] = 100 * aggregate['semantic_corrections_accepted'] / len(results)
    write_csv(output / 'per_instance_final_results.csv', results)
    write_csv(output / 'final_rankings.csv', final_ranks)
    write_json(output / 'aggregate_metrics.json', aggregate)
    return aggregate


def run_dataset(dataset, total, batch_size, seed):
    started = time.time()
    output = OUT / dataset
    output.mkdir(parents=True, exist_ok=True)
    selected = select_instances(dataset, total, seed)
    wanted, groups = load_rankings(dataset, selected)
    required = {item for row in wanted.values() for item in row['history']}
    required.update(row['candidate_item_id'] for rows in groups.values() for row in rows)
    mapping, vectors, embedding_report = build_embeddings(dataset, required, output, batch_size)
    corrected, comparison = corrected_rows(dataset, wanted, groups, mapping, vectors)
    feature_rows, labels = make_dataset(wanted, corrected, comparison)
    manifest = [{'instance_id': key, 'user_id': row['user_id'],
                 'experiment_split': row['experiment_split'],
                 'history_length': len(row['history']), 'candidate_count': len(groups[key])}
                for key, row in wanted.items()]
    candidate_rows = []
    for key, rows in corrected.items():
        split = wanted[key]['experiment_split']
        for row in rows:
            candidate_rows.append({'instance_id': key, 'user_id': row['user_id'],
                                   'experiment_split': split,
                                   'candidate_item_id': row['candidate_item_id'],
                                   'behavioral_score': row['behavioral_score'],
                                   'behavioral_rank': row['behavioral_rank'],
                                   'semantic_score': row['semantic_score'],
                                   'corrected_score': row['corrected_score'],
                                   'corrected_rank': row['corrected_rank'], 'label': row['label']})
    write_csv(output / 'sample_manifest.csv', manifest)
    write_csv(output / 'candidate_rankings.csv', candidate_rows)
    write_csv(output / 'benefit_features.csv', feature_rows)
    write_csv(output / 'benefit_labels.csv', labels)
    selected_model, probabilities, predictor_report = train_predictors(dataset, feature_rows, labels, output)
    aggregate = final_evaluation(dataset, wanted, corrected, comparison, probabilities, output)
    report = {'status': 'completed', 'dataset': dataset, 'seed': seed,
              'instances': {name: len(rows) for name, rows in selected.items()},
              'unique_users': len({row['user_id'] for rows in selected.values() for row in rows}),
              'candidates': len(candidate_rows), 'unique_required_items': len(required),
              'embedding': {key: value for key, value in embedding_report.items() if key != 'required_ids'},
              'selected_predictor': selected_model, 'final_test': aggregate,
              'elapsed_seconds': time.time() - started,
              'leakage_checks': ['train/validation/test users are disjoint',
                                 'semantic user vector uses saved pre-event history only',
                                 'clicked/target labels are evaluation targets, never predictor features',
                                 'model selection uses validation metrics only',
                                 'final gate evaluation uses untouched test users only'],
              'limitations': ('Laptop-scale 500-user experiment. MIND uses saved impression candidates; '
                              'Amazon uses saved sampled-negative candidate sets, so metrics are not directly comparable.')}
    write_json(output / 'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instances', type=int, default=500,
                        help='Total unique users per dataset; 60%%/20%%/20%% split')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--dataset', choices=('mind', 'amazon', 'both'), default='both')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    selected = ('mind', 'amazon') if args.dataset == 'both' else (args.dataset,)
    reports = {dataset: run_dataset(dataset, args.instances, args.batch_size, args.seed)
               for dataset in selected}
    write_json(OUT / 'report.json', {'status': 'completed', 'reports': reports})
    print(json.dumps({dataset: {'status': report['status'],
                                'elapsed_seconds': report['elapsed_seconds'],
                                'selected_predictor': report['selected_predictor'],
                                'final_test': report['final_test']}
                      for dataset, report in reports.items()}, indent=2))


if __name__ == '__main__':
    main()
