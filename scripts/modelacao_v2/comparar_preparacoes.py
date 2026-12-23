import os; os.makedirs('outputs/v2', exist_ok=True)
import sys, time, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0,'src')
R='.'  # correr a partir da raiz do repositório
import pandas as pd, numpy as np, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from preparacao_v2 import PreparacaoV2
tr=pd.read_csv(R+'/notebooks/dataset_train.csv',low_memory=False); y=tr.AGE_RANGE.values
cfg=sys.argv[1]
skf=StratifiedKFold(5,shuffle=True,random_state=42)
def build(cfg, a, b):
    if cfg=='atual':
        sys.path.insert(0,R)
        from src.preparar_dados import DataPreprocessor
        p=DataPreprocessor(); Xa=p.fit_transform(a.drop(columns=['AGE_RANGE'])); Xb=p.transform(b.drop(columns=['AGE_RANGE']))
        return Xa, Xb
    kw=dict(v2=dict(), v21=dict(), v2_sem_scores=dict(scores=False), v2_sem_flags=dict(flags_especiais=False),
            v2_cat=dict(one_hot=False))[cfg]
    p=PreparacaoV2(**kw); return p.fit_transform(a), p.transform(b)
oof=np.zeros((len(tr),16)); t=time.time()
for k,(i,j) in enumerate(skf.split(tr,y)):
    Xa,Xb=build(cfg,tr.iloc[i],tr.iloc[j])
    m=lgb.LGBMClassifier(n_estimators=2000,learning_rate=0.05,num_leaves=31,min_child_samples=20,
        colsample_bytree=0.4,subsample=0.8,subsample_freq=1,reg_lambda=1.0,class_weight='balanced',
        verbose=-1,n_jobs=2,random_state=42)
    m.fit(Xa,y[i],eval_set=[(Xb,y[j])],callbacks=[lgb.early_stopping(100,verbose=False)])
    oof[j]=m.predict_proba(Xb)
    print(cfg,k,round(f1_score(y[j],oof[j].argmax(1),average='macro'),4),m.best_iteration_,round(time.time()-t),flush=True)
f=f1_score(y,oof.argmax(1),average='macro')
np.save(f'outputs/v2/oof_{cfg}.npy',oof)
json.dump({'cfg':cfg,'macro_f1':f,'n_features':int(Xa.shape[1])},open(f'outputs/v2/res_{cfg}.json','w'))
print('FINAL',cfg,round(f,4),Xa.shape[1])
