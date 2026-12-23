import pandas as pd, numpy as np, pickle
from sklearn.metrics import f1_score
R='notebooks/'
tr=pd.read_csv(R+'dataset_train.csv',low_memory=False); te=pd.read_csv(R+'dataset_test_X.csv',low_memory=False)
y=tr.AGE_RANGE.values
y_,data=pickle.load(open('outputs/modelos/folds_oh_m.pkl','rb'))
cols=[c for c in tr.columns if c not in('AGE_RANGE','PID','HHID')]
S=tr[cols].astype(str); St=te[cols].astype(str)
def mine(idx, alpha):
    yy=y[idx]; base=np.bincount(yy,minlength=16)/len(yy); cum=np.cumsum(base)
    rules=[]
    for c in cols:
        g=pd.Series(yy).groupby(S[c].values[idx])
        for v,a in g:
            n=len(a); lo,hi=a.min(),a.max()
            if lo==0 and hi==15: continue
            p_out=(cum[lo-1] if lo>0 else 0)+(1-cum[hi])   # prob. base de cair fora do intervalo
            if (1-p_out)**n < alpha: rules.append((c,v,lo,hi))
    return rules
def interval(Sdf, rules):
    lo=np.zeros(len(Sdf),int); hi=np.full(len(Sdf),15)
    for c,v,a,b in rules:
        m=(Sdf[c].values==v); lo[m]=np.maximum(lo[m],a); hi[m]=np.minimum(hi[m],b)
    return lo,hi
def mask(P,lo,hi):
    P=P.copy(); k=np.arange(16)
    ok=lo<=hi
    M=(k[None,:]>=lo[:,None])&(k[None,:]<=hi[:,None])
    P[ok]=np.where(M[ok],P[ok],0)
    return P
F=lambda a,b: f1_score(a,b,average='macro')
models=['lgb_ordw2_m','lgb_ord_m','xgb_ordw2_m']
O={m:np.load(f'outputs/modelos/oof_{m}.npy') for m in models}
O['media3']=(O['lgb_ordw2_m']+O['lgb_ord_m']+O['xgb_ordw2_m'])/3
for alpha in [1e-3,1e-4,1e-6]:
    LO=np.zeros(len(y),int); HI=np.full(len(y),15); nr=[]
    for i,j,*_ in data:
        r=mine(i,alpha); nr.append(len(r)); lo,hi=interval(S.iloc[j],r); LO[j]=lo; HI[j]=hi
    viol=((y<LO)|(y>HI)).sum()
    print(f'alpha={alpha}: regras por fold ~{int(np.mean(nr))}, casos reais fora do intervalo (regra errada) = {viol}, largura média {np.mean(HI-LO):.2f}')
    for m,P in O.items():
        b=F(y,P.argmax(1)); a=F(y,mask(P,LO,HI).argmax(1))
        print(f'   {m:14s} sem regras {b:.4f}  com regras {a:.4f}  ({a-b:+.4f})')
