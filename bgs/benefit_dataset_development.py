"""Step 6: inference-time instance features, with separately stored Step 5 targets."""
import csv
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def records(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)

def key(row, dataset):
    return str(row['impression_id']) if dataset == 'mind' else f"{row['user_id']}:{row['timestamp_ms']}"

def features(rows, history_length):
    n = len(rows)
    if n < 2:
        raise ValueError('Top-two margin unavailable for fewer than two candidates')
    b = [float(r['behavioral_score']) for r in rows]
    if any(r['semantic_score_available'] != 'True' for r in rows):
        raise ValueError('Semantic scores unavailable; no imputation performed')
    s = [float(r['semantic_score']) for r in rows]
    f = {}
    for name, values in [('behavioral', b), ('semantic', s)]:
        ordered = sorted(values, reverse=True)
        f.update({name+'_mean':st.mean(values), name+'_maximum':max(values),
                  name+'_minimum':min(values), name+'_variance':st.pvariance(values),
                  name+'_margin':ordered[0]-ordered[1]})
    rb = sorted(rows, key=lambda r:int(r['behavioral_rank']))
    rs = sorted(rows, key=lambda r:int(r['corrected_rank']))
    for rank in ('behavioral_rank','corrected_rank'):
        if sorted(int(r[rank]) for r in rows) != list(range(1,n+1)):
            raise ValueError('Invalid rank permutation')
    if len({r['candidate_item_id'] for r in rows}) != n:
        raise ValueError('Duplicate candidate')
    d = [abs(int(r['behavioral_rank'])-int(r['corrected_rank'])) for r in rows]
    f.update(behavioral_top_score=float(rb[0]['behavioral_score']), history_length=history_length,
             candidate_count=n, average_semantic_similarity=st.mean(s),
             mean_absolute_displacement=st.mean(d), maximum_displacement=max(d),
             changed_positions=sum(x>0 for x in d), changed_percentage=100*sum(x>0 for x in d)/n)
    for k in (5,10):
        f[f'top_{k}_overlap'] = len({r['candidate_item_id'] for r in rb[:k]} & {r['candidate_item_id'] for r in rs[:k]})/min(k,n)
    f['score_difference'] = st.mean(abs(float(r['normalized_behavioral_score'])-float(r['normalized_semantic_score'])) for r in rows)
    bc, sc = [x-st.mean(b) for x in b], [x-st.mean(s) for x in s]
    denominator = math.sqrt(sum(x*x for x in bc)*sum(x*x for x in sc))
    f['score_correlation_defined'] = int(denominator>0)
    f['score_correlation'] = sum(x*y for x,y in zip(bc,sc))/denominator if denominator else 0.0
    if not all(math.isfinite(x) for x in f.values()):
        raise ValueError('Nonfinite feature')
    return f

def write_csv(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run(dataset):
    out=ROOT/'outputs/benefit_dataset_development'/dataset
    out.mkdir(parents=True,exist_ok=True)
    try:
        selected=list(records(ROOT/f'outputs/semantic_development/{dataset}/instance_ids.jsonl'))
        ids={key(r,dataset):r['user_id'] for r in selected}
        assert len(ids)==len(selected)==20, 'Expected exactly 20 distinct saved instances'
        groups=defaultdict(list)
        for r in read(ROOT/f'outputs/semantic_correction_development/{dataset}/rs_candidates.csv'):
            groups[r['recommendation_instance_id']].append(r)
        labels=read(ROOT/f'outputs/ranking_comparison_development/{dataset}/per_instance_comparison.csv')
        targets={r['instance_id']:r for r in labels}
        assert len(targets)==len(labels)==20 and set(groups)==set(ids)==set(targets), 'Instance alignment failed'
        path=ROOT/('outputs/processed/dev.jsonl' if dataset=='mind' else 'outputs/amazon/processed/valid.jsonl')
        histories={}
        for row in records(path):
            instance=key(row,dataset)
            if instance in ids:
                assert instance not in histories, 'Ambiguous history mapping'
                assert row['user_id']==ids[instance], 'History user mismatch'
                histories[instance]=len(row['history'])
        assert set(histories)==set(ids), 'Missing history'
        inputs=[]; outputs=[]; combined=[]
        for instance in ids:
            target=targets[instance]
            assert target['user_id']==ids[instance] and all(r['user_id']==ids[instance] for r in groups[instance]), 'User mismatch'
            assert len(groups[instance])==int(target['candidate_count']), 'Candidate count mismatch'
            values=features(groups[instance],histories[instance])
            gain=float(target['gain_ndcg_10'])
            assert math.isfinite(gain)
            outcome='beneficial' if gain>1e-12 else 'harmful' if gain < -1e-12 else 'neutral'
            assert target['outcome']==outcome, 'Inconsistent Step 5 target'
            inputs.append({'instance_id':instance, **values})
            outputs.append({'instance_id':instance,'benefit':int(gain>1e-12),'gain_at_10':gain,'outcome':outcome,'harm':int(outcome=='harmful')})
            combined.append({'instance_id':instance, **{'feature__'+k:v for k,v in values.items()}, **{'target__'+k:v for k,v in outputs[-1].items() if k!='instance_id'}})
        counts=Counter(r['outcome'] for r in outputs)
        previous=json.loads((ROOT/f'outputs/ranking_comparison_development/{dataset}/report.json').read_text())
        for outcome in ('beneficial','neutral','harmful'):
            assert counts[outcome]==previous['aggregate'][outcome+'_instances']
        descriptions={k:{'source':'Step 4 saved scores/ranks (Step 3 selected history for history_length)',
                         'leakage_assessment':'Computed without outcome labels; available after scoring and before gating'} for k in values}
        definitions={
            'variance':'Population variance','margin':'Largest minus second-largest raw score',
            'overlap':'Intersection of Rb and Rs top-k IDs divided by min(k, candidate count)',
            'score_difference':'Mean absolute difference of saved within-instance normalized behavioral and semantic scores',
            'score_correlation':'Pearson correlation of raw scores; undefined for constant vectors. Encoded as 0 with score_correlation_defined=0; this is a placeholder, not measured zero correlation.',
            'average_semantic_similarity':'Alias of semantic_mean; redundant intentionally to match requested feature list',
            'mean_absolute_displacement':'Mean absolute difference between Rb and Rs ranks',
            'changed_percentage':'100 times changed candidate count divided by candidate count'}
        for name,rows in [('features',inputs),('labels',outputs),('benefit_dataset',combined)]:
            write_csv(out/(name+'.csv'),rows)
        (out/'feature_descriptions.json').write_text(json.dumps({'features':descriptions,'definitions':definitions,'identifier_columns':['instance_id'],'identifier_rule':'Join key only, never a predictor input','input_columns':list(values),'target_columns':list(outputs[0])[1:]},indent=2))
        report={'status':'completed','instances':20,'feature_count':len(values),'outcomes':dict(counts),
                'benefit_1':sum(r['benefit'] for r in outputs),'benefit_0':sum(1-r['benefit'] for r in outputs),
                'undefined_correlations':sum(1-r['score_correlation_defined'] for r in inputs),
                'checks':'Unique IDs, exact Step 3/4/5 alignment, finite features, label agreement and Step 5 counts passed',
                'limitations':'20 instances are too small for reliable Benefit Predictor training. Histories rely on upstream temporal validity; Amazon sampled candidates and MIND impression candidates are different protocols.'}
        (out/'report.json').write_text(json.dumps(report,indent=2))
        print(dataset,json.dumps(report))
    except Exception as exc:
        (out/'report.json').write_text(json.dumps({'status':'failed','error':str(exc)},indent=2))
        raise

if __name__=='__main__':
    for dataset in ('mind','amazon'):
        run(dataset)
