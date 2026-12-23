"""Modelos finais treinados com 100% do treino (nº de iterações fixo, validado em CV com exp.py fixo).
uso: python3 -I final.py <ord|ordexp> <n_iter> <seeds separados por vírgula>"""
import sys, pickle, time, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')
import numpy as np, pandas as pd, lightgbm as lgb, os
from sklearn.utils.class_weight import compute_sample_weight
from preparacao_v2 import PreparacaoV2
modo, NIT, seeds = sys.argv[1], int(sys.argv[2]), [int(s) for s in sys.argv[3].split(',')]
cache = sys.argv[4] if len(sys.argv) > 4 else 'outputs/modelos/full.pkl'
if os.path.exists(cache):
    y, A, T = pickle.load(open(cache, 'rb'))
else:
    R = 'notebooks/'
    tr = pd.read_csv(R + 'dataset_train.csv', low_memory=False); te = pd.read_csv(R + 'dataset_test_X.csv', low_memory=False)
    y = tr.AGE_RANGE.values; p = PreparacaoV2(); A = p.fit_transform(tr); T = p.transform(te)
    pickle.dump((y, A, T), open(cache, 'wb'))
print(A.shape, T.shape, flush=True)
BASE = dict(learning_rate=0.08, num_leaves=15, min_child_samples=40, colsample_bytree=0.3,
            subsample=0.8, subsample_freq=1, reg_lambda=2.0, verbose=-1, n_jobs=2, n_estimators=NIT)
sw = compute_sample_weight('balanced', y) ** 0.5
def toP(G):
    G = np.minimum.accumulate(G, axis=1)
    c = np.hstack([np.ones((len(G), 1)), G, np.zeros((len(G), 1))]); return np.clip(c[:, :-1] - c[:, 1:], 1e-6, 1)
T0 = time.time()
for s in seeds:
    G = np.zeros((len(T), 15))
    if modo == 'ord':
        for c in range(15):
            m = lgb.LGBMClassifier(**BASE, random_state=s).fit(A, (y > c).astype(int), sample_weight=sw)
            G[:, c] = m.predict_proba(T)[:, 1]
    else:
        n = len(A); Ae = pd.concat([A] * 15, ignore_index=True); Ae['limiar'] = np.repeat(np.arange(15), n)
        m = lgb.LGBMClassifier(**BASE, random_state=s).fit(Ae, (np.tile(y, 15) > Ae.limiar.values).astype(int), sample_weight=np.tile(sw, 15))
        Te = pd.concat([T] * 15, ignore_index=True); Te['limiar'] = np.repeat(np.arange(15), len(T))
        G = m.predict_proba(Te)[:, 1].reshape(15, len(T)).T
    np.save(f'outputs/modelos/full_{modo}{"_viz" if "viz" in cache else ""}_s{s}.npy', toP(G)); print(modo, s, round(time.time() - T0), 's', flush=True)
