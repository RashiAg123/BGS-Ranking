"""Step 7: user-separated development smoke tests only."""
import csv
import json
from pathlib import Path
import numpy as np
import joblib
import sklearn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

ROOT=Path(__file__).resolve().parents[1]
ALLOWED=('behavioral_mean behavioral_maximum behavioral_minimum behavioral_variance behavioral_margin semantic_mean semantic_maximum semantic_minimum semantic_variance semantic_margin behavioral_top_score history_length candidate_count average_semantic_similarity mean_absolute_displacement maximum_displacement changed_positions changed_percentage top_5_overlap top_10_overlap score_difference score_correlation_defined score_correlation').split()

def read(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))

def indexed(rows):
    result={r['instance_id']:r for r in rows}
    if len(result)!=len(rows): raise ValueError('Duplicate instance IDs')
    return result

def split(X,y,groups):
    train,valid=next(GroupShuffleSplit(n_splits=1,test_size=0.3,random_state=42).split(X,y,groups))
    if set(groups[train]) & set(groups[valid]): raise ValueError('User overlap')
    if len(set(y[train]))!=2: raise ValueError('Training split has only one class; no split search performed')
    return train,valid

def run(dataset):
    source=ROOT/'outputs/benefit_dataset_development'/dataset
    out=ROOT/'outputs/benefit_predictor_development'/dataset
    out.mkdir(parents=True,exist_ok=True)
    f=indexed(read(source/'features.csv')); labels=indexed(read(source/'labels.csv'))
    users=indexed(read(ROOT/f'outputs/ranking_comparison_development/{dataset}/per_instance_comparison.csv'))
    descriptions=json.loads((source/'feature_descriptions.json').read_text())
    if set(descriptions['input_columns'])!=set(ALLOWED): raise ValueError('Unexpected feature schema')
    if set(f)!=set(labels) or not set(f)<=set(users) or len(f)!=20: raise ValueError('Sample alignment failed')
    ids=list(f)
    if any(set(r)!=set(ALLOWED)|{'instance_id'} for r in f.values()): raise ValueError('Unexpected predictor column')
    # Drop exact semantic-mean alias before fitting.
    columns=[c for c in ALLOWED if c!='average_semantic_similarity']
    X=np.array([[float(f[i][c]) for c in columns] for i in ids])
    y=np.array([int(labels[i]['benefit']) for i in ids])
    groups=np.array([users[i]['user_id'] for i in ids])
    if not np.isfinite(X).all() or not set(y)<= {0,1}: raise ValueError('Invalid inputs/labels')
    for i in ids:
        if int(labels[i]['benefit'])!=int(float(labels[i]['gain_at_10'])>1e-12): raise ValueError('Inconsistent target')
    train,valid=split(X,y,groups)
    models={'logistic_regression':make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',random_state=42,max_iter=2000)),
            'random_forest':RandomForestClassifier(n_estimators=100,max_depth=3,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1)}
    predictions=[]
    config={'seed':42,'split':'One fixed 70/30 GroupShuffleSplit by user; no search or tuning',
            'input_columns':columns,'excluded_columns':['instance_id','average_semantic_similarity'],
            'preprocessing':'LR StandardScaler fitted only on training rows; RF raw features',
            'class_weight':'balanced from training labels','probability_threshold':0.5,
            'sklearn_version':sklearn.__version__,'models':{}}
    for name,model in models.items():
        model.fit(X[train],y[train])
        probabilities=model.predict_proba(X[valid])[:,list(model.classes_).index(1)]
        if not np.isfinite(probabilities).all(): raise ValueError('Invalid probabilities')
        joblib.dump(model,out/(name+'_smoke.joblib'))
        restored=joblib.load(out/(name+'_smoke.joblib'))
        if not np.allclose(probabilities,restored.predict_proba(X[valid])[:,1]): raise ValueError('Model serialization mismatch')
        config['models'][name]={k:str(v) for k,v in model.get_params().items()}
        for index,p in zip(valid,probabilities):
            predictions.append(dict(instance_id=ids[index],model=name,benefit_probability=float(p),predicted_benefit=int(p>=0.5),split='validation_smoke_only'))
    with (out/'predictions.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(predictions[0])); writer.writeheader(); writer.writerows(predictions)
    def counts(indices): return {'negative':int(sum(y[indices]==0)),'positive':int(sum(y[indices]==1))}
    report={'status':'development_smoke_test_only','instances':len(ids),'features_supplied':23,'features_used':len(columns),
            'unique_users':len(set(groups)),'missing_or_nonfinite_values':0,'class_counts':counts(np.arange(len(ids))),
            'train_size':len(train),'validation_size':len(valid),'train_classes':counts(train),'validation_classes':counts(valid),
            'train_instance_ids':[ids[i] for i in train],'validation_instance_ids':[ids[i] for i in valid],
            'user_overlap':0,'metrics':None,
            'metrics_reason':'20 instances are insufficient for meaningful performance comparison. ROC-AUC, PR-AUC, precision, recall, F1 and Brier intentionally not reported as reliable evaluation.',
            'limitation':'Models are smoke-test artifacts only, not validated or calibrated predictors. No final evaluation or gate was performed.',
            'checks':['schema whitelist','label alignment','finite inputs','disjoint users and instances','train-only scaling','model save/load prediction agreement']}
    (out/'configuration.json').write_text(json.dumps(config,indent=2))
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(dataset,json.dumps(report))

if __name__=='__main__':
    for dataset in ('mind','amazon'): run(dataset)
