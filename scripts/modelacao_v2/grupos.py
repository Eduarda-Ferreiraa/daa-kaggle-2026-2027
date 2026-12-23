import numpy as np, pickle
from sklearn.metrics import f1_score
y,data=pickle.load(open('outputs/modelos/folds_oh_m.pkl','rb'))
cert=np.zeros(len(y),bool); emin=np.zeros(len(y)); nt=np.zeros(len(y))
for i,j,Xa,Xb,_ in data: cert[j]=Xb.certeza_55_59.values==1; emin[j]=np.nan_to_num(Xb.escalao_minimo.values); nt[j]=np.nan_to_num(Xb.porta_mulher_ate_59.values)
k=np.arange(16)
def F(P):
    P=P.copy(); P[cert]=0; P[cert,9]=1; P[k[None,:]<emin[:,None]]=0; P[(nt==1)[:,None]&(k[None,:]>9)]=0; q=P.argmax(1)
    return round(f1_score(y,q,average='macro'),4),[round(f1_score(y[j],q[j],average='macro'),4) for _,j,*_ in data]
L=lambda m: np.load(f'outputs/modelos/oof_{m}.npy'); M=lambda ms: sum(L(m) for m in ms)/len(ms)
bo=M(['e_ordfix','base_fix_s100','base_fix_s200','lgb_ordw2_m','lgbT_s1_m','lgbT_s2_m','lgbT_s3_m','lgbT_s4_m'])
vo=M(['v_ordfix','viz_fix_s100','viz_fix_s200'])
be=M(['e_expfix','e_ordexp']); ve=M(['v_expfix','v_expfix_s100'])
