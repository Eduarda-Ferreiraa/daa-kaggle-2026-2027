# matriz completa (todo o treino) + vizinhança, para os modelos finais
import sys; sys.path.insert(0, 'scripts/modelacao_v2')
import numpy as np, pandas as pd, pickle
from sklearn.model_selection import StratifiedKFold
from viz import vizinhos_rotulo, vizinhos_livres, PIDtr, PIDte
y,A,T=pickle.load(open('outputs/modelos/full.pkl','rb'))
La=pd.DataFrame(index=range(len(y)),columns=vizinhos_rotulo(PIDte[:2],PIDtr,y).columns,dtype=float)
for a,b in StratifiedKFold(5,shuffle=True,random_state=7).split(A,y):
    La.iloc[b]=vizinhos_rotulo(PIDtr[b],PIDtr[a],y[a]).values
Lt=vizinhos_rotulo(PIDte,PIDtr,y)
V={c:np.concatenate([A[c].values,T[c].values]) for c in ['porta_55_mais','reformado','estudante','n_pessoas_agregado','viuvo','filhos_menores_25']}
Pall=np.concatenate([PIDtr,PIDte])
A2=pd.concat([A.reset_index(drop=True),La,vizinhos_livres(PIDtr,Pall,V)],axis=1)
T2=pd.concat([T.reset_index(drop=True),Lt,vizinhos_livres(PIDte,Pall,V)],axis=1)
pickle.dump((y,A2,T2),open('outputs/modelos/full_viz.pkl','wb')); print(A2.shape,T2.shape)
