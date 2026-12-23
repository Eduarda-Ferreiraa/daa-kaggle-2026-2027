"""Experiências extra (mesmos 5 folds, early stopping só no split interno).
uso: python3 -I exp.py <modo> <nome> [json params]
modos:
  ord      ordinal 15 binários (como lgb_ordw2), com opções:
           frac (fração do treino do fold usada), topk (seleção de variáveis aninhada), seed
  ordexp   ordinal com dados expandidos: um só modelo com a feature 'limiar'
"""
import sys, pickle, json, time, warnings, os; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
modo, nome = sys.argv[1], sys.argv[2]
O = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
y, data = pickle.load(open(O.get('pkl', 'outputs/modelos/folds_oh_m.pkl'), 'rb'))
K = 16; T0 = time.time()
oof = np.zeros((len(y), K)); tst = 0; info = {'fold_f1': [], 'train_f1': [], 'iters': [], 'opts': O}

def toP(G):
    G = np.minimum.accumulate(G, axis=1)
    c = np.hstack([np.ones((len(G), 1)), G, np.zeros((len(G), 1))]); return np.clip(c[:, :-1] - c[:, 1:], 1e-6, 1)
f1 = lambda yt, P: f1_score(yt, P.argmax(1), average='macro')
BASE = dict(n_estimators=1500, learning_rate=0.08, num_leaves=15, min_child_samples=40, colsample_bytree=0.3,
            subsample=0.8, subsample_freq=1, reg_lambda=2.0, verbose=-1, n_jobs=2)
BASE.update(O.get('lgb', {}))

for k, (i, j, Xa, Xb, Xt) in enumerate(data):
    seed = O.get('seed', 0) + k
    ya = y[i]
    a, b = train_test_split(np.arange(len(ya)), test_size=0.15, stratify=ya, random_state=k)
    FIXO = O.get('fixo')  # nº fixo de iterações, treina em TODO o treino do fold (sem split interno)
    if FIXO: a = np.arange(len(ya))
    if O.get('frac', 1) < 1:
        a, _ = train_test_split(a, train_size=O['frac'], stratify=ya[a], random_state=k)
    cols = list(Xa.columns)
    if O.get('topk'):  # seleção aninhada: importância de um modelo rápido só em Xa[a]
        m = lgb.LGBMClassifier(**{**BASE, 'n_estimators': 300, 'learning_rate': 0.1, 'random_state': seed})
        m.fit(Xa.iloc[a], ya[a], sample_weight=(compute_sample_weight('balanced', ya[a]) ** .5))
        imp = pd.Series(m.booster_.feature_importance('gain'), index=cols).sort_values(ascending=False)
        cols = list(imp.index[:O['topk']])
    A, B, T = Xa[cols], Xb[cols], Xt[cols]
    sw = compute_sample_weight('balanced', ya) ** O.get('wpow', 0.5)
    if modo == 'ord':
        Gb, Gt, Gtr = np.zeros((len(B), 15)), np.zeros((len(T), 15)), np.zeros((len(a), 15)); its = []
        for c in range(15):
            yy = (ya > c).astype(int)
            if FIXO:
                m = lgb.LGBMClassifier(**{**BASE, 'n_estimators': FIXO, 'random_state': seed}); m.fit(A.iloc[a], yy[a], sample_weight=sw[a]); its.append(FIXO)
            else:
                m = lgb.LGBMClassifier(**{**BASE, 'random_state': seed})
                m.fit(A.iloc[a], yy[a], sample_weight=sw[a], eval_set=[(A.iloc[b], yy[b])],
                      callbacks=[lgb.early_stopping(100, verbose=False)]); its.append(m.best_iteration_)
            Gb[:, c], Gt[:, c], Gtr[:, c] = [m.predict_proba(X)[:, 1] for X in (B, T, A.iloc[a])]
        it = int(np.mean(its))
    elif modo == 'cbord':
        from catboost import CatBoostClassifier
        CB = dict(iterations=3000, learning_rate=0.06, depth=6, rsm=0.3, l2_leaf_reg=5, border_count=64, thread_count=2, verbose=0)
        CB.update(O.get('cb', {}))
        Gb, Gt, Gtr = np.zeros((len(B), 15)), np.zeros((len(T), 15)), np.zeros((len(a), 15)); its = []
        for c in range(15):
            yy = (ya > c).astype(int)
            if FIXO:
                m = CatBoostClassifier(**{**CB, 'iterations': FIXO, 'random_seed': seed}); m.fit(A.iloc[a], yy[a], sample_weight=sw[a]); its.append(FIXO)
            else:
                m = CatBoostClassifier(**{**CB, 'random_seed': seed})
                m.fit(A.iloc[a], yy[a], sample_weight=sw[a], eval_set=(A.iloc[b], yy[b]), early_stopping_rounds=150); its.append(m.get_best_iteration())
            Gb[:, c], Gt[:, c], Gtr[:, c] = [m.predict_proba(X)[:, 1] for X in (B, T, A.iloc[a])]
        it = int(np.mean(its))
    elif modo == 'ordexp':
        def expand(X, yv=None, w=None):
            n = len(X); Xe = pd.concat([X] * 15, ignore_index=True)
            Xe['limiar'] = np.repeat(np.arange(15), n)
            ye = None if yv is None else (np.tile(yv, 15) > Xe['limiar'].values).astype(int)
            we = None if w is None else np.tile(w, 15)
            return Xe, ye, we
        Ea, ea, wa = expand(A.iloc[a], ya[a], sw[a]); Eb, eb, _ = expand(A.iloc[b], ya[b])
        if FIXO:
            m = lgb.LGBMClassifier(**{**BASE, 'n_estimators': FIXO, 'random_state': seed}); m.fit(Ea, ea, sample_weight=wa); it_fixo = FIXO
        else:
            m = lgb.LGBMClassifier(**{**BASE, 'n_estimators': 4000, 'random_state': seed})
            m.fit(Ea, ea, sample_weight=wa, eval_set=[(Eb, eb)], callbacks=[lgb.early_stopping(100, verbose=False)])
        pr = lambda X: m.predict_proba(expand(X)[0])[:, 1].reshape(15, len(X)).T
        Gb, Gt, Gtr = pr(B), pr(T), pr(A.iloc[a]); it = FIXO or m.best_iteration_
    pb, pt, ptr = toP(Gb), toP(Gt), toP(Gtr)
    oof[j] = pb; tst = tst + pt / 5
    info['fold_f1'].append(round(f1(y[j], pb), 4)); info['train_f1'].append(round(f1(ya[a], ptr), 4)); info['iters'].append(it)
    print(nome, k, info['fold_f1'][-1], 'treino', info['train_f1'][-1], 'it', it, round(time.time() - T0), 's', flush=True)
info['oof_f1'] = round(f1(y, oof), 4); info['fold_std'] = round(float(np.std(info['fold_f1'])), 4)
info['gap'] = round(float(np.mean(info['train_f1']) - info['oof_f1']), 4)
np.save(f'outputs/modelos/oof_{nome}.npy', oof); np.save(f'outputs/modelos/test_{nome}.npy', tst)
json.dump(info, open(f'outputs/modelos/info_{nome}.json', 'w'), default=str)
print('FINAL', json.dumps(info, default=str))
