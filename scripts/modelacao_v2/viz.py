"""Variáveis de vizinhança por PID (os PIDs estão ordenados geograficamente -> vizinhos = mesma zona).
Sem fuga: rótulos dos vizinhos vêm SÓ de linhas de treino; para as linhas de treino usa-se codificação
out-of-fold interna (5 partes), por isso nenhuma linha vê o seu próprio rótulo nem o de quem a valida."""
import numpy as np, pandas as pd, pickle
from sklearn.model_selection import StratifiedKFold
R = 'notebooks/'
tr = pd.read_csv(R + 'dataset_train.csv', low_memory=False); te = pd.read_csv(R + 'dataset_test_X.csv', low_memory=False)
PIDtr, PIDte = tr.PID.values, te.PID.values
JANELAS = [10, 30, 80]

def vizinhos_rotulo(pid_alvo, pid_fonte, y_fonte, excluir_proprio=True):
    """média/prop. de rótulos das linhas-fonte com |PID-p|<=w (excluindo o próprio PID)."""
    o = np.argsort(pid_fonte); pf, yf = pid_fonte[o], y_fonte[o].astype(float)
    cs = np.concatenate([[0], np.cumsum(yf)]); c55 = np.concatenate([[0], np.cumsum(yf >= 9)])
    out = {}
    for w in JANELAS:
        lo = np.searchsorted(pf, pid_alvo - w, 'left'); hi = np.searchsorted(pf, pid_alvo + w, 'right')
        n = hi - lo; s = cs[hi] - cs[lo]; s55 = c55[hi] - c55[lo]
        # excluir o próprio se estiver na fonte
        pos = np.searchsorted(pf, pid_alvo); dentro = (pos < len(pf)) & (pf[np.minimum(pos, len(pf) - 1)] == pid_alvo)
        if excluir_proprio:
            yy = np.where(dentro, yf[np.minimum(pos, len(pf) - 1)], 0)
            n = n - dentro; s = s - yy; s55 = s55 - (dentro & (yy >= 9))
        with np.errstate(invalid='ignore', divide='ignore'):
            out[f'viz{w}_idade'] = np.where(n > 0, s / n, np.nan)
            out[f'viz{w}_prop55'] = np.where(n > 0, s55 / n, np.nan)
    return pd.DataFrame(out)

def vizinhos_livres(pid_alvo, Ptodos, V):
    """médias de variáveis SEM rótulo (treino+teste) na vizinhança, excluindo o próprio."""
    o = np.argsort(Ptodos); pf = Ptodos[o]; out = {}
    for nome, v in V.items():
        vf = np.nan_to_num(v[o].astype(float)); cs = np.concatenate([[0], np.cumsum(vf)])
        for w in [30]:
            lo = np.searchsorted(pf, pid_alvo - w, 'left'); hi = np.searchsorted(pf, pid_alvo + w, 'right')
            pos = np.searchsorted(pf, pid_alvo); own = vf[np.minimum(pos, len(pf) - 1)]
            out[f'vizL{w}_{nome}'] = (cs[hi] - cs[lo] - own) / np.maximum(hi - lo - 1, 1)
    return pd.DataFrame(out)

def adicionar(Xa, Xb, Xt, i, j, ytr, seed):
    # rótulos: validação j e teste usam todo o treino do fold i
    Lb = vizinhos_rotulo(PIDtr[j], PIDtr[i], ytr[i]); Lt = vizinhos_rotulo(PIDte, PIDtr[i], ytr[i])
    # treino do fold: out-of-fold interno
    La = pd.DataFrame(index=range(len(i)), columns=Lb.columns, dtype=float)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(i, ytr[i]):
        La.iloc[b] = vizinhos_rotulo(PIDtr[i][b], PIDtr[i][a], ytr[i][a]).values
    return La, Lb, Lt

if __name__ == '__main__':
    y, data = pickle.load(open('outputs/modelos/folds_oh_m.pkl', 'rb'))
    # variáveis livres de rótulo (iguais em todos os folds): porta55, reformado, estudante, n_pessoas
    novo = []
    for k, (i, j, Xa, Xb, Xt) in enumerate(data):
        La, Lb, Lt = adicionar(Xa, Xb, Xt, i, j, y, k)
        # livres: construir vetor de treino completo a partir de Xa/Xb deste fold
        V = {}
        for c in ['porta_55_mais', 'reformado', 'estudante', 'n_pessoas_agregado', 'viuvo', 'filhos_menores_25']:
            v = np.empty(len(y)); v[i] = Xa[c].values; v[j] = Xb[c].values
            V[c] = np.concatenate([v, Xt[c].values])
        Pall = np.concatenate([PIDtr, PIDte])
        Fa, Fb, Ft = [vizinhos_livres(P, Pall, V) for P in (PIDtr[i], PIDtr[j], PIDte)]
        Xa2 = pd.concat([Xa.reset_index(drop=True), La.reset_index(drop=True), Fa], axis=1)
        Xb2 = pd.concat([Xb.reset_index(drop=True), Lb, Fb], axis=1)
        Xt2 = pd.concat([Xt.reset_index(drop=True), Lt, Ft], axis=1)
        novo.append((i, j, Xa2, Xb2, Xt2)); print(k, Xa2.shape, flush=True)
    pickle.dump((y, novo), open('outputs/modelos/folds_viz.pkl', 'wb'))
    from scipy.stats import spearmanr
    k0 = novo[0]
    for c in [c for c in k0[3].columns if c.startswith('viz')]:
        print(c, 'corr na validação', round(spearmanr(k0[3][c], y[k0[1]], nan_policy='omit')[0], 3))
