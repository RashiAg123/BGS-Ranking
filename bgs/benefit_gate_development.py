"""Step 8 ranking-level gate logic. Current predictors are smoke-only: no experiment."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def unit_interval(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError('Probability and threshold must be finite numbers in [0,1]')
    return value

def select_ranking(instance_id,user_id,rb,rs,probability,threshold=0.5):
    """rb/rs are ordered lists of {candidate_item_id, score, ...}; copy one whole list."""
    unit_interval(probability)
    unit_interval(threshold)
    for ranking in (rb,rs):
        ids=[r['candidate_item_id'] for r in ranking]
        if not ids or len(set(ids))!=len(ids):
            raise ValueError('Empty ranking or duplicate candidate IDs')
    if {r['candidate_item_id'] for r in rb}!={r['candidate_item_id'] for r in rs}:
        raise ValueError('Candidate sets do not match')
    accepted=probability>threshold
    return dict(instance_id=instance_id,user_id=user_id,predicted_benefit_probability=probability,
                threshold=threshold,gate_decision='apply_semantic_correction' if accepted else 'keep_behavioral_ranking',
                selected_ranking='Rs' if accepted else 'Rb',final_candidate_ranking=deepcopy(rs if accepted else rb))

def gate_batch(instances,threshold=0.5):
    unit_interval(threshold)
    ids=[r['instance_id'] for r in instances]
    if len(set(ids))!=len(ids): raise ValueError('Duplicate instance decision')
    return [select_ranking(threshold=threshold,**r) for r in instances]

def run(threshold):
    unit_interval(threshold)
    for dataset in ('mind','amazon'):
        source=ROOT/f'outputs/benefit_predictor_development/{dataset}'
        report=json.loads((source/'report.json').read_text())
        out=ROOT/f'outputs/benefit_gate_development/{dataset}'
        out.mkdir(parents=True,exist_ok=True)
        config={'threshold':threshold,'rule':'Rs if probability > threshold; otherwise Rb',
                'scope':'Whole ranking only; preserve selected order and scores',
                'threshold_status':'Initial development setting; not optimized'}
        result={'status':'blocked_insufficient_training_data','gate_logic_implemented':True,
                'predictor_status':report['status'],'models_loaded':[],
                'available_model_artifacts':[p.name for p in source.glob('*.joblib')],
                'instances_in_source':report['instances'],'instances_gated':0,
                'predicted_probabilities':None,'semantic_corrections_applied':None,
                'behavioral_rankings_retained':None,'final_rankings_generated':False,
                'reason':report.get('limitation','Predictor validity has not been established'),
                'next_requirement':'A validated predictor and explicit out-of-sample prediction provenance are needed before wiring real predictions to this gate.',
                'note':'No dummy predictions, default decisions, or final ranking files are emitted. Independent tests use synthetic fixtures only.'}
        if report['status']!='development_smoke_test_only':
            result['status']='blocked_predictor_validation_review_required'
        (out/'configuration.json').write_text(json.dumps(config,indent=2))
        (out/'report.json').write_text(json.dumps(result,indent=2))
        print(dataset,json.dumps(result))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threshold',type=float,default=0.5)
    run(parser.parse_args().threshold)
