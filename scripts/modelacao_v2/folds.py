import sys, pickle, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'src')
import pandas as pd, numpy as np
from sklearn.model_selection import StratifiedKFold
from preparacao_v2 import PreparacaoV2
R='notebooks/'
tr=pd.read_csv(R+'dataset_train.csv',low_memory=False); te=pd.read_csv(R+'dataset_test_X.csv',low_memory=False)
y=tr.AGE_RANGE.values
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(tr,y))
for oh in [True]:
    data=[]
    for i,j in folds:
        p=PreparacaoV2(one_hot=oh); Xa=p.fit_transform(tr.iloc[i]); Xb=p.transform(tr.iloc[j]); Xt=p.transform(te)
        data.append((i,j,Xa,Xb,Xt))
    pickle.dump((y,data),open(f'outputs/modelos/folds_{"oh" if oh else "cat"}_m.pkl','wb'))
    print('ok',oh,Xa.shape)
