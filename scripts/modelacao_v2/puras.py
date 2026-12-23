import numpy as np, pandas as pd, pickle
R='notebooks/'
d=pd.read_csv(R+'dataset_train.csv',low_memory=False); te=pd.read_csv(R+'dataset_test_X.csv',low_memory=False)
y=d.AGE_RANGE.values
y_,data=pickle.load(open('outputs/modelos/folds_oh_m.pkl','rb'))
S=['lgb_ordw2_m','lgbT_s1_m','lgbT_s2_m','lgbT_s3_m','lgbT_s4_m']
P=(sum(np.load(f'outputs/modelos/oof_{m}.npy') for m in S)/5+np.load('outputs/modelos/oof_e_expfix.npy'))/2; p=P.argmax(1)
rows=[]
for c in d.columns:
    if c in ('PID','HHID','AGE_RANGE','REFYEAR','COUNTRY'): continue
    for sx in [None,'Masculino','Feminino']:
        base=d if sx is None else d[d.SEX==sx]
        for v,g in base.groupby(base[c].astype(str)):
            if len(g)<30: continue
            yy=y[g.index]; lo,hi=yy.min(),yy.max()
            if lo==0 and hi==15: continue
            viol=((p[g.index]<lo)|(p[g.index]>hi)).sum()
            nte=((te[c].astype(str)==v)&((te.SEX==sx) if sx else True)).sum()
            rows.append((c,sx,v[:40],len(g),lo,hi,viol,nte))
r=pd.DataFrame(rows,columns=['col','sexo','valor','n','min','max','viol_pred','n_teste'])
print(r[r.viol_pred>0].sort_values('viol_pred',ascending=False).head(40).to_string())
print('total regras puras',len(r))
r.to_csv('regras_puras.csv',index=False)
