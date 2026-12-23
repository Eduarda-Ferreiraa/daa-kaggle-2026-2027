"""Vizinhança v3 = v1 + médias ponderadas por proximidade (kernel exponencial) e média dos k vizinhos rotulados mais próximos.
Mesmas regras sem fuga: rótulos só do treino; out-of-fold interno para as linhas de treino."""
import sys; sys.path.insert(0, 'scripts/modelacao_v2')
import numpy as np, pandas as pd, pickle
from sklearn.model_selection import StratifiedKFold
from viz import PIDtr, PIDte

def kernel(pid_alvo, pid_fonte, y_fonte, R=60):
    o = np.argsort(pid_fonte); pf, yf = pid_fonte[o], y_fonte[o].astype(float)
    lo = np.searchsorted(pf, pid_alvo - R, 'left'); hi = np.searchsorted(pf, pid_alvo + R, 'right')
    out = {f'k{s}_idade': np.full(len(pid_alvo), np.nan) for s in (3, 10)}
    for kk in (2, 4, 8): out[f'nn{kk}_idade'] = np.full(len(pid_alvo), np.nan)
    out['nn1_dist'] = np.full(len(pid_alvo), np.nan)
    for t in range(len(pid_alvo)):
        P = pf[lo[t]:hi[t]]; Y = yf[lo[t]:hi[t]]; d = np.abs(P - pid_alvo[t]); m = d > 0
        P, Y, d = P[m], Y[m], d[m]
        if len(d) == 0: continue
        for s in (3, 10):
            w = np.exp(-d / s); out[f'k{s}_idade'][t] = (w * Y).sum() / w.sum()
        o2 = np.argsort(d, kind='stable')
        for kk in (2, 4, 8): out[f'nn{kk}_idade'][t] = Y[o2[:kk]].mean()
        out['nn1_dist'][t] = d[o2[0]]
    return pd.DataFrame(out)

def construir(Pa_i, Pb, Pt, ya, seed):
    Kb = kernel(Pb, Pa_i, ya); Kt = kernel(Pt, Pa_i, ya)
    Ka = pd.DataFrame(index=range(len(Pa_i)), columns=Kb.columns, dtype=float)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(Pa_i, ya):
        Ka.iloc[b] = kernel(Pa_i[b], Pa_i[a], ya[a]).values
    return Ka, Kb, Kt

if __name__ == '__main__':
    if sys.argv[1] == 'folds':
        y, data = pickle.load(open('outputs/modelos/folds_viz.pkl', 'rb')); novo = []
        for k, (i, j, Xa, Xb, Xt) in enumerate(data):
            Ka, Kb, Kt = construir(PIDtr[i], PIDtr[j], PIDte, y[i], k)
            novo.append((i, j, pd.concat([Xa, Ka], axis=1), pd.concat([Xb, Kb], axis=1), pd.concat([Xt, Kt], axis=1)))
            print(k, novo[-1][2].shape, flush=True)
        pickle.dump((y, novo), open('outputs/modelos/folds_viz3.pkl', 'wb'))
        from scipy.stats import spearmanr
        for c in Kb.columns: print(c, round(spearmanr(Kb[c], y[j], nan_policy='omit')[0], 3))
    else:
        y, A, T = pickle.load(open('outputs/modelos/full_viz.pkl', 'rb')); i = np.arange(len(y))
        Ka, _, Kt = construir(PIDtr, PIDtr[:2], PIDte, y, 7)
        pickle.dump((y, pd.concat([A, Ka], axis=1), pd.concat([T, Kt], axis=1)), open('outputs/modelos/full_viz3.pkl', 'wb'))
        print('ok')
