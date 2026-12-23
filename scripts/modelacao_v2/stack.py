import sys, json, pickle, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
D = 'outputs/modelos/'
y, data = pickle.load(open(D + 'folds_oh.pkl', 'rb'))
Xt = data[0][4]
cert_tr = np.zeros(len(y), bool)
for i, j, Xa, Xb, _ in data:
    cert_tr[j] = Xb.certeza_55_59.values == 1
cert_te = Xt.certeza_55_59.values == 1
modelos = [m for m in sys.argv[1].split(',')]
O = {m: np.load(D + f'oof_{m}.npy') for m in modelos}
T = {m: np.load(D + f'test_{m}.npy') for m in modelos}
F = lambda yt, p: f1_score(yt, p, average='macro')
outer = list(StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(len(y)), y))


def regra(P, cert):
    P = P.copy(); P[cert] = 0; P[cert, 9] = 1; return P


def pesos_classe(P, yy):
    w = np.ones(16); best = F(yy, (P * w).argmax(1))
    for _ in range(2):
        for c in range(16):
            for f in [0.7, 0.8, 0.9, 1.1, 1.25, 1.4, 1.6]:
                w2 = w.copy(); w2[c] *= f; s = F(yy, (P * w2).argmax(1))
                if s > best + 1e-5: best, w = s, w2
    return w


def blend_pesos(Ps, yy):
    # pesos não negativos da média de probabilidades (subida por coordenadas)
    w = np.ones(len(Ps)) / len(Ps); mix = lambda w: sum(wi * p for wi, p in zip(w, Ps))
    best = F(yy, mix(w).argmax(1))
    for _ in range(3):
        for i in range(len(Ps)):
            for d in [-0.15, -0.08, 0.08, 0.15, 0.3]:
                w2 = w.copy(); w2[i] = max(0, w2[i] + d)
                if w2.sum() == 0: continue
                w2 /= w2.sum(); s = F(yy, mix(w2).argmax(1))
                if s > best + 1e-5: best, w = s, w2
    return w


def meta_X(src, idx=None):
    cols = []
    for m in modelos:
        p = src[m] if idx is None else src[m][idx]
        cols.append(np.log(np.clip(p, 1e-6, 1)) if p.ndim == 2 else p[:, None])
    return np.hstack(cols)


res = {}
probs_ok = [m for m in modelos if O[m].ndim == 2]
for m in probs_ok:
    res[f'{m} (argmax)'] = F(y, regra(O[m], cert_tr).argmax(1))
# avaliação aninhada: tudo o que se ajusta (pesos do blend, pesos por classe, meta-modelo) só vê 4/5 do OOF
pred = {k: np.zeros(len(y), int) for k in ['melhor_simples+pesos', 'blend', 'blend+pesos', 'stack', 'stack+pesos']}
melhor = max(probs_ok, key=lambda m: res[f'{m} (argmax)'])
for i, j in outer:
    P = regra(O[melhor], cert_tr)
    w = pesos_classe(P[i], y[i]); pred['melhor_simples+pesos'][j] = (P[j] * w).argmax(1)
    bw = blend_pesos([O[m][i] for m in probs_ok], y[i])
    B = regra(sum(wi * O[m] for wi, m in zip(bw, probs_ok)), cert_tr)
    pred['blend'][j] = B[j].argmax(1)
    w = pesos_classe(B[i], y[i]); pred['blend+pesos'][j] = (B[j] * w).argmax(1)
    Xi, Xj = meta_X(O, i), meta_X(O, j)
    lr = LogisticRegression(C=0.05, max_iter=2000, class_weight='balanced')
    lr.fit(Xi, y[i])
    # probabilidades do meta-modelo no treino interno via CV interna, para ajustar pesos sem fuga
    inner = np.zeros((len(i), 16))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=1).split(Xi, y[i]):
        inner[b] = LogisticRegression(C=0.05, max_iter=2000, class_weight='balanced').fit(Xi[a], y[i][a]).predict_proba(Xi[b])
    Sj = regra(lr.predict_proba(Xj), cert_tr[j]); pred['stack'][j] = Sj.argmax(1)
    w = pesos_classe(regra(inner, cert_tr[i]), y[i]); pred['stack+pesos'][j] = (Sj * w).argmax(1)
for k, v in pred.items():
    res[k + ' [aninhado]'] = F(y, v)
    res[k + ' por fold'] = [round(F(y[j], v[j]), 4) for _, j in outer]
print('melhor modelo simples:', melhor)
for k, v in res.items(): print(f'{k:40s} {v if isinstance(v, list) else round(v, 4)}')

# ---- previsões finais para o teste (ajustes feitos no OOF completo)
sub = {}
P = regra(O[melhor], cert_tr); w = pesos_classe(P, y)
sub['A_melhor_simples+pesos'] = (regra(T[melhor], cert_te) * w).argmax(1)
bw = blend_pesos([O[m] for m in probs_ok], y); print('pesos do blend', dict(zip(probs_ok, bw.round(3))))
B = regra(sum(wi * O[m] for wi, m in zip(bw, probs_ok)), cert_tr); w = pesos_classe(B, y)
sub['B_blend+pesos'] = (regra(sum(wi * T[m] for wi, m in zip(bw, probs_ok)), cert_te) * w).argmax(1)
XO, XT = meta_X(O), meta_X(T)
lr = LogisticRegression(C=0.05, max_iter=2000, class_weight='balanced').fit(XO, y)
inner = np.zeros((len(y), 16))
for a, b in StratifiedKFold(5, shuffle=True, random_state=1).split(XO, y):
    inner[b] = LogisticRegression(C=0.05, max_iter=2000, class_weight='balanced').fit(XO[a], y[a]).predict_proba(XO[b])
w = pesos_classe(regra(inner, cert_tr), y)
sub['C_stack+pesos'] = (regra(lr.predict_proba(XT), cert_te) * w).argmax(1)
for k, v in sub.items():
    pd.DataFrame({'AGE_RANGE': v.astype(int)}).to_csv(D + f'sub_{k}.csv', index=False)
    print(k, len(v), np.bincount(v, minlength=16))
json.dump({k: (v if isinstance(v, list) else round(float(v), 4)) for k, v in res.items()}, open(D + 'stack_res.json', 'w'), indent=1)
