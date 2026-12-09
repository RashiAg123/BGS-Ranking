"""Macro-averaged binary ranking metrics; zero-positive lists score zero."""
import math


def ranking_metrics(labels):
    result = {}
    total = sum(labels)
    for k in (5, 10):
        top = labels[:k]
        result[f'Recall@{k}'] = sum(top) / total if total else 0.0
        result[f'MRR@{k}'] = next((1 / rank for rank, label in enumerate(top, 1) if label), 0.0)
        dcg = sum(label / math.log2(rank + 1) for rank, label in enumerate(top, 1))
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, total) + 1))
        result[f'NDCG@{k}'] = dcg / ideal if ideal else 0.0
    return result
