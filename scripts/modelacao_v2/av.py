import numpy as np, pickle, sys
from sklearn.metrics import f1_score
y,data=pickle.load(open('outputs/modelos/folds_oh_m.pkl','rb'))
cert=np.zeros(len(y),bool)
for i,j,Xa,Xb,_ in data: cert[j]=Xb.certeza_55_59.values==1
def F(P):
    P=P.copy();P[cert]=0;P[cert,9]=1;q=P.argmax(1)
    return round(f1_score(y,q,average='macro'),4),[round(f1_score(y[j],q[j],average='macro'),4) for _,j,*_ in data]
L=lambda m: np.load(f'outputs/modelos/oof_{m}.npy')
S=['lgb_ordw2_m','lgbT_s1_m','lgbT_s2_m','lgbT_s3_m','lgbT_s4_m']
s5=sum(L(m) for m in S)/5
for spec in sys.argv[1:]:
    parts=[p.split('*') for p in spec.split('+')]
    P=sum(float(w)*(s5 if m=='s5' else L(m)) for w,m in parts)/sum(float(w) for w,_ in parts)
    print(spec,F(P))
