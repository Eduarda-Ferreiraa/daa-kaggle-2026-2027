import numpy as np, pickle, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
y,data=pickle.load(open('outputs/modelos/folds_oh.pkl','rb')); Xt=data[0][4]
cert=np.zeros(len(y),bool)
for i,j,Xa,Xb,_ in data: cert[j]=Xb.certeza_55_59.values==1
F=lambda a,b: f1_score(a,b,average='macro')
O={m:np.load(f'outputs/modelos/oof_{m}.npy') for m in ['lgb_ord','xgb_ord','xgb_clf','lgb_clf','mlp']}
def regra(P,c): P=P.copy(); P[c]=0; P[c,9]=1; return P
outer=list(StratifiedKFold(5,shuffle=True,random_state=7).split(y,y))
def thr_fit(E,yy):
    t=np.arange(15)+0.5; best=F(yy,np.searchsorted(t,E))
    for _ in range(3):
        for k in range(15):
            for d in [-0.3,-0.15,-0.07,0.07,0.15,0.3]:
                t2=t.copy(); t2[k]+=d; t2=np.sort(t2); s=F(yy,np.searchsorted(t2,E))
                if s>best+1e-5: best,t=s,t2
    return t
fixed={'ord_media(0.75/0.25)':0.75*O['lgb_ord']+0.25*O['xgb_ord'],
       'blend_fixo(.57,.19,.13,.06,.06)':.57*O['lgb_ord']+.19*O['xgb_ord']+.13*O['xgb_clf']+.06*O['lgb_clf']+.06*O['mlp']}
for n,P in fixed.items():
    P=regra(P,cert); print(n,'argmax',round(F(y,P.argmax(1)),4))
    E=(P*np.arange(16)).sum(1); pr=np.zeros(len(y),int)
    for i,j in outer: t=thr_fit(E[i],y[i]); pr[j]=np.searchsorted(t,E[j])
    print(n,'valor esperado+limiares [aninhado]',round(F(y,pr),4),[round(F(y[j],pr[j]),4) for _,j in outer])
    # mediana da distribuição (decisão ordinal clássica)
    med=(np.cumsum(P,1)>=0.5).argmax(1); print(n,'mediana',round(F(y,med),4))
