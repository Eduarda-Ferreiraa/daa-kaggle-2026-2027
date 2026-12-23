import sys, numpy as np, pickle, warnings, itertools; warnings.filterwarnings('ignore')
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
y,data=pickle.load(open('outputs/modelos/folds_oh_m.pkl','rb'))
cert=np.zeros(len(y),bool)
for i,j,Xa,Xb,_ in data: cert[j]=Xb.certeza_55_59.values==1
F=lambda a,b: f1_score(a,b,average='macro')
M=sys.argv[1].split(',')
O={m:np.load(f'outputs/modelos/oof_{m}.npy') for m in M}
def regra(P,c): P=P.copy(); P[c]=0; P[c,9]=1; return P
for m in M: print(f'{m:16s} {F(y,regra(O[m],cert).argmax(1)):.4f}')
outer=list(StratifiedKFold(5,shuffle=True,random_state=7).split(y,y))
def fitw(idx):
    w=np.ones(len(M))/len(M); mix=lambda w,ii: sum(wi*O[m][ii] for wi,m in zip(w,M))
    best=F(y[idx],regra(mix(w,idx),cert[idx]).argmax(1))
    for _ in range(3):
        for k in range(len(M)):
            for d in [-.15,-.08,.08,.15,.3]:
                w2=w.copy(); w2[k]=max(0,w2[k]+d)
                if w2.sum()==0: continue
                w2/=w2.sum(); s=F(y[idx],regra(mix(w2,idx),cert[idx]).argmax(1))
                if s>best+1e-5: best,w=s,w2
    return w
pred=np.zeros(len(y),int)
for i,j in outer:
    w=fitw(i); pred[j]=regra(sum(wi*O[m][j] for wi,m in zip(w,M)),cert[j]).argmax(1)
print('BLEND aprendido [aninhado]',round(F(y,pred),4),[round(F(y[j],pred[j]),4) for _,j in outer])
w=fitw(np.arange(len(y))); print('pesos (OOF completo):',dict(zip(M,np.round(w,3))))
eq=regra(sum(O[m] for m in M)/len(M),cert).argmax(1); print('média simples',round(F(y,eq),4))
