"""Pseudo-labelling com o ordinal LGBM (iterações fixas).
CV: por fold, passo 1 treina em Xa e prevê o TESTE; junta ao treino as linhas de teste mais confiantes
(rótulo = argmax, peso reduzido); passo 2 re-treina e avalia em Xb (a validação nunca é usada).
uso: python3 -I pseudo.py <nome> '<json: frac, w, seed, pkl, fixo>'"""
import sys, pickle, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
nome = sys.argv[1]; O = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
FR, PW, FIXO = O.get('frac', 0.4), O.get('w', 0.5), O.get('fixo', 280)
BASE = dict(n_estimators=FIXO, learning_rate=0.08, num_leaves=15, min_child_samples=40, colsample_bytree=0.3,
            subsample=0.8, subsample_freq=1, reg_lambda=2.0, verbose=-1, n_jobs=2)
K = np.arange(16)
def toP(G):
    G = np.minimum.accumulate(G, axis=1)
    c = np.hstack([np.ones((len(G), 1)), G, np.zeros((len(G), 1))]); return np.clip(c[:, :-1] - c[:, 1:], 1e-6, 1)
def regras(P, X):
    P = P.copy(); c = X.certeza_55_59.values == 1; P[c] = 0; P[c, 9] = 1
    e = np.nan_to_num(X.escalao_minimo.values); P[K[None, :] < e[:, None]] = 0
    nt = np.nan_to_num(X.porta_mulher_ate_59.values) == 1; P[nt[:, None] & (K[None, :] > 9)] = 0
    return P / P.sum(1, keepdims=True)
def treina_prev(A, yA, w, Xs, seed):
    G = [np.zeros((len(X), 15)) for X in Xs]
    for c in range(15):
        m = lgb.LGBMClassifier(**BASE, random_state=seed).fit(A, (yA > c).astype(int), sample_weight=w)
        for g, X in zip(G, Xs): g[:, c] = m.predict_proba(X)[:, 1]
    return [toP(g) for g in G]
def pseudo_set(Pt, Xt):
    Pt = regras(Pt, Xt); conf = Pt.max(1); sel = conf >= np.quantile(conf, 1 - FR)
    return sel, Pt.argmax(1)

if __name__ == '__main__':
    T0 = time.time()
    if O.get('full'):  # modelo final: passo 1 = ensemble final já calculado (P1 em ficheiro)
        y, A, T = pickle.load(open(O['full'], 'rb')); P1 = np.load(O['p1'])
        sel, lab = pseudo_set(P1, T); out = 0
        A2 = pd.concat([A, T[sel]], ignore_index=True); y2 = np.concatenate([y, lab[sel]])
        w2 = compute_sample_weight('balanced', y2) ** 0.5; w2[len(y):] *= PW
        for s in O.get('seeds', [0]):
            out = out + treina_prev(A2, y2, w2, [T], s)[0]; print('seed', s, round(time.time() - T0), flush=True)
        np.save(O['out'], out / len(O.get('seeds', [0]))); print('pseudo-rotuladas', sel.sum()); sys.exit()
    y, data = pickle.load(open(O.get('pkl', 'outputs/modelos/folds_viz.pkl'), 'rb'))
    oof = np.zeros((len(y), 16)); tst = 0; ff = []
    for k, (i, j, Xa, Xb, Xt) in enumerate(data):
        s = O.get('seed', 0) + k; ya = y[i]; w = compute_sample_weight('balanced', ya) ** 0.5
        _, Pt1 = treina_prev(Xa, ya, w, [Xb.iloc[:1], Xt], s)
        sel, lab = pseudo_set(Pt1, Xt)
        A2 = pd.concat([Xa, Xt[sel]], ignore_index=True); y2 = np.concatenate([ya, lab[sel]])
        w2 = compute_sample_weight('balanced', y2) ** 0.5; w2[len(ya):] *= PW
        Pb, Pt = treina_prev(A2, y2, w2, [Xb, Xt], s)
        oof[j] = Pb; tst = tst + Pt / 5; ff.append(round(f1_score(y[j], Pb.argmax(1), average='macro'), 4))
        print(nome, k, ff[-1], 'pseudo', sel.sum(), round(time.time() - T0), 's', flush=True)
    np.save(f'outputs/modelos/oof_{nome}.npy', oof); np.save(f'outputs/modelos/test_{nome}.npy', tst)
    print('FINAL', nome, round(f1_score(y, oof.argmax(1), average='macro'), 4), ff)
