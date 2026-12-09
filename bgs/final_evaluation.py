"""Step 9 final evaluation; explicitly blocked when saved Rf is unavailable."""
import csv
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path
from .metrics import ranking_metrics

ROOT=Path(__file__).resolve().parents[1]
TOL=1e-12
def outcome(g):
    return 'beneficial' if g>TOL else 'harmful' if g < -TOL else 'neutral'

def evaluate_three(rb,rs,rf,labels,selected):
    """Ordered candidate IDs and a single shared binary relevance mapping."""
    for ranking in (rb,rs,rf):
        if not ranking or len(set(ranking))!=len(ranking) or set(ranking)!=set(labels):
            raise ValueError('Missing labels, duplicates or candidate mismatch')
    if any(v not in (0,1) for v in labels.values()): raise ValueError('Invalid relevance')
    if selected not in ('Rb','Rs') or rf!=(rs if selected=='Rs' else rb):
        raise ValueError('Final ordering does not match saved selected source')
    metrics={name:ranking_metrics([labels[i] for i in ranking]) for name,ranking in [('Rb',rb),('Rs',rs),('Rf',rf)]}
    gains={name:metrics[name]['NDCG@10']-metrics['Rb']['NDCG@10'] for name in ('Rs','Rf')}
    return {'metrics':metrics,'gains':gains,'harm':{k:int(v < -TOL) for k,v in gains.items()},
            'outcomes':{k:outcome(v) for k,v in gains.items()}}

def read_csv(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')

def run(dataset):
    base=ROOT/'outputs'
    gate=json.loads((base/f'benefit_gate_development/{dataset}/report.json').read_text())
    predictor=json.loads((base/f'benefit_predictor_development/{dataset}/report.json').read_text())
    rows=read_csv(base/f'ranking_comparison_development/{dataset}/per_instance_comparison.csv')
    assert len(rows)==20 and len({r['instance_id'] for r in rows})==20
    if gate.get('final_rankings_generated'):
        raise ValueError('New final-ranking artifacts require schema and out-of-sample provenance validation before evaluation')
    out=base/'final_evaluation'/dataset
    out.mkdir(parents=True,exist_ok=True)
    metrics={}
    for ranking in ('rb','rs'):
        metrics[ranking]={}
        for name in ('ndcg_5','ndcg_10','mrr_5','mrr_10','recall_5','recall_10'):
            values=[float(r[ranking+'_'+name]) for r in rows]
            if not all(math.isfinite(v) for v in values):raise ValueError('Nonfinite saved metric')
            metrics[ranking]['mean_'+name]=st.mean(values)
            if name.startswith('ndcg'):metrics[ranking]['median_'+name]=st.median(values)
    counts=Counter()
    output=[]
    for row in rows:
        gain=float(row['rs_ndcg_10'])-float(row['rb_ndcg_10'])
        assert abs(gain-float(row['gain_ndcg_10']))<=TOL and outcome(gain)==row['outcome']
        counts[outcome(gain)]+=1
        record={k:v for k,v in row.items() if k in ('instance_id','user_id','dataset','candidate_count') or k.startswith(('rb_','rs_'))}
        for name in ('ndcg_5','ndcg_10','mrr_5','mrr_10','recall_5','recall_10'):record['rf_'+name]=''
        record.update(gain_semantic_10=gain,harm_semantic=int(gain < -TOL),outcome_semantic=outcome(gain),
                      gain_gated_10='',harm_gated='',outcome_gated='',gate_decision='',
                      evaluation_status='blocked_missing_valid_predictor_and_Rf')
        output.append(record)
    with (out/'per_instance_results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    save(out/'aggregate_metrics.json',{'source':'Existing Step 5 metrics; no new three-ranking experiment',
         'rb_rs_sample_size':20,'three_ranking_sample_size':0,**metrics,'rf':None})
    gain_report={'semantic_mean_gain':st.mean(float(r['gain_semantic_10']) for r in output),
                 'semantic_outcomes':{k:{'count':counts[k],'percentage':counts[k]*5} for k in ('beneficial','neutral','harmful')},
                 'semantic_harm_rate':counts['harmful']/20,'gated_mean_gain':None,'gated_harm_rate':None,
                 'gate_accepted':None,'gate_retained':None,'gate_acceptance_percentage':None}
    save(out/'gain_harm_report.json',gain_report)
    save(out/'evaluation_config.json',{'tolerance':TOL,'metrics':'Existing bgs.metrics.ranking_metrics',
         'missing_value_rule':'Blank CSV values and JSON null mean unavailable, never zero.',
         'protocol':'MIND impressions' if dataset=='mind' else 'Amazon sampled next-item validation',
         'input_source':'Step 5 saved per-instance metrics; Step 7/8 readiness reports'})
    report={'status':'blocked_final_evaluation','instances_available':20,'valid_three_ranking_instances':0,
            'instances_missing_final_evaluation_data':20,'missing_instance_ids':[r['instance_id'] for r in rows],
            'predictor_status':predictor['status'],'gate_status':gate['status'],
            'reason':'Only smoke-test predictors exist and Step 8 produced no probabilities, decisions or Rf.',
            'verification':{'semantic_gain_matches_step5':True,'counts_match_rows':sum(counts.values())==len(rows),
                            'three_ranking_alignment':'not verifiable: Rf absent','gate_decision_match':'not verifiable: decisions absent',
                            'predictor_input_leakage':'No predictor invoked by Step 9'},
            'limitation':'Twenty development instances per domain do not support generalization claims. No actual benefit-gated experiment completed.'}
    save(out/'report.json',report)
    print(dataset,json.dumps({'report':report,'gain_harm':gain_report,'metrics':metrics}))

if __name__=='__main__':
    for dataset in ('mind','amazon'):run(dataset)
