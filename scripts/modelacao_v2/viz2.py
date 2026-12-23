"""Vizinhança v2: janelas que não atravessam regiões (PID deslocado por região) + mais variáveis da zona.
Mesma lógica sem fuga que viz.py (rótulos só do treino; out-of-fold interno no treino)."""
import sys; sys.path.insert(0, 'scripts/modelacao_v2')
import numpy as np, pandas as pd, pickle
from sklearn.model_selection import StratifiedKFold
import viz
from viz import vizinhos_rotulo, vizinhos_livres
R = viz.R
tr = pd.read_csv(R + 'dataset_train.csv', low_memory=False); te = pd.read_csv(R + 'dataset_test_X.csv', low_memory=False)
cod = {r: k for k, r in enumerate(sorted(pd.concat([tr.REGION, te.REGION]).astype(str).unique()))}
off = lambda d: d.PID.values + d.REGION.astype(str).map(cod).values * 1_000_000
PIDtr, PIDte = off(tr), off(te)
viz.JANELAS = [15, 40, 100]
LIVRES = ['porta_55_mais', 'reformado', 'estudante', 'n_pessoas_agregado', 'viuvo', 'filhos_menores_25',
          'HATLEVEL', 'HHINCOME', 'empregado', 'solteiro', 'vive_so', 'n_criancas_agregado', 'porta_mulher_ate_59']

def construir(Xa, Xb, Xt, i, j, ytr, seed, Pa_i, Pb, Pt, Pall, V):
    Lb = vizinhos_rotulo(Pb, Pa_i, ytr[i]); Lt = vizinhos_rotulo(Pt, Pa_i, ytr[i])
    La = pd.DataFrame(index=range(len(i)), columns=Lb.columns, dtype=float)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(i, ytr[i]):
        La.iloc[b] = vizinhos_rotulo(Pa_i[b], Pa_i[a], ytr[i][a]).values
    Fa, Fb, Ft = [vizinhos_livres(P, Pall, V) for P in (Pa_i, Pb, Pt)]
    cat = lambda X, L, F: pd.concat([X.reset_index(drop=True), L.reset_index(drop=True).add_prefix('r'), F.add_prefix('r')], axis=1)
    return cat(Xa, La, Fa), cat(Xb, Lb, Fb), cat(Xt, Lt, Ft)

if __name__ == '__main__':
    modo = sys.argv[1]
    if modo == 'folds':
        y, data = pickle.load(open('outputs/modelos/folds_oh_m.pkl', 'rb')); novo = []
        for k, (i, j, Xa, Xb, Xt) in enumerate(data):
            V = {}
            for c in LIVRES:
                v = np.empty(len(y)); v[i] = Xa[c].values; v[j] = Xb[c].values
                V[c] = np.concatenate([v, Xt[c].values])
            out = construir(Xa, Xb, Xt, i, j, y, k, PIDtr[i], PIDtr[j], PIDte, np.concatenate([PIDtr, PIDte]), V)
            novo.append((i, j) + out); print(k, out[0].shape, flush=True)
        pickle.dump((y, novo), open('outputs/modelos/folds_viz2.pkl', 'wb'))
    else:  # completo
        y, A, T = pickle.load(open('outputs/modelos/full.pkl', 'rb'))
        V = {c: np.concatenate([A[c].values, T[c].values]) for c in LIVRES}
        i = np.arange(len(y))
        A2, _, T2 = construir(A, A.iloc[:2], T, i, i[:2], y, 7, PIDtr, PIDtr[:2], PIDte, np.concatenate([PIDtr, PIDte]), V)
        pickle.dump((y, A2, T2), open('outputs/modelos/full_viz2.pkl', 'wb')); print(A2.shape, T2.shape)
