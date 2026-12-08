from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import TargetEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
import joblib

ROOT = Path(__file__).resolve().parent
ID, TARGET, SEED = 'building_id', 'damage_grade', 42
GRADES = [1, 2, 3]

def boosted_tree():
    return HistGradientBoostingClassifier(loss='log_loss', max_iter=220, max_leaf_nodes=63, learning_rate=.09, min_samples_leaf=35, l2_regularization=2, early_stopping=False, random_state=SEED)

class OrdinalBoosting(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.array(GRADES)
        self.threshold_models_ = [boosted_tree().fit(X, np.asarray(y)>c) for c in GRADES[:-1]]
        return self
    def predict_proba(self, X):
        a,b = [m.predict_proba(X)[:,1] for m in self.threshold_models_]
        cross = b>a
        a[cross] = b[cross] = (a[cross]+b[cross])/2
        return np.column_stack([1-a,a-b,b])
    def predict(self,X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

def prepare(frame, categorical):
    x = frame.drop(columns=ID, errors='ignore').copy()
    x[categorical] = x[categorical].astype(str)
    x['age_995'] = x.age.eq(995).astype('int8')
    x['age'] = x.age.mask(x.age.eq(995))
    return x

def train(root=ROOT):
    folder = next((p for p in [root/'data',root] if all((p/n).exists() for n in ['train_values.csv','train_labels.csv'])),None)
    if folder is None: raise FileNotFoundError('Place both training CSV files in data/.')
    v = pd.read_csv(folder/'train_values.csv'); l = pd.read_csv(folder/'train_labels.csv')
    y = v[[ID]].merge(l,on=ID,validate='one_to_one',how='left')[TARGET]
    if y.isna().any() or set(y)!=set(GRADES): raise ValueError('Invalid training labels')
    cat = [c for c in v if c.startswith('geo_level_')] + v.select_dtypes(include=['object','string']).columns.tolist()
    x = prepare(v,cat)
    dev, rem = train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=SEED)
    val, test = train_test_split(rem,test_size=.5,stratify=y.iloc[rem],random_state=SEED)
    idx = np.concatenate([dev,val])
    pipe = make_pipeline(ColumnTransformer([('category',TargetEncoder(target_type='multiclass',smooth=20,cv=5,shuffle=True,random_state=SEED),cat)],remainder='passthrough'),OrdinalBoosting())
    pipe.fit(x.iloc[idx],y.iloc[idx])
    features = v.drop(columns=ID)
    schema = {c: {'kind':'category','options':sorted(features[c].unique().tolist())} if c in cat else {'kind':'flag' if c.startswith('has_') else 'number','min':int(features[c].min()),'max':int(features[c].max())} for c in features}
    bundle = dict(model=pipe,categorical=cat,schema=schema,examples=features.iloc[test[:20]].to_dict('records'),geo=features[[c for c in cat if c.startswith('geo_level_')]].drop_duplicates().to_dict('records'))
    joblib.dump(bundle,root/'damage_model.joblib',compress=3)
    return bundle

def predict(bundle, frame):
    schema=bundle['schema']; missing=set(schema)-set(frame)
    if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    x=frame[list(schema)].copy()
    for c,s in schema.items():
        if s['kind']=='category':
            if not x[c].isin(s['options']).all(): raise ValueError(f'Unknown or missing category: {c}')
        else:
            x[c]=pd.to_numeric(x[c],errors='raise')
            if not (x[c].between(s['min'],s['max']) & (x[c]%1==0)).all(): raise ValueError(f'Invalid integer or range: {c}')
    geo=pd.DataFrame(bundle['geo']); keys=list(geo.columns)
    if not x[keys].merge(geo.assign(_valid=True),on=keys,how='left')['_valid'].fillna(False).all(): raise ValueError('Geographic IDs must form an observed combination.')
    p=bundle['model'].predict_proba(prepare(x,bundle['categorical']))
    out=pd.DataFrame(p,columns=['grade_1_probability','grade_2_probability','grade_3_probability'])
    out.insert(0,TARGET,np.asarray(GRADES)[p.argmax(axis=1)])
    if ID in frame: out.insert(0,ID,frame[ID].to_numpy())
    return out
