import sys, pickle, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
nome=sys.argv[1]; T0=time.time(); SUF=sys.argv[2] if len(sys.argv)>2 else ''
cat = nome.startswith('cat')
y,data=pickle.load(open(f'outputs/modelos/folds_{"cat" if cat else "oh"}{SUF}.pkl','rb'))
K=16; reg = nome in ('lgb_reg',)
oof=np.zeros(len(y)) if reg else np.zeros((len(y),K)); tst=None; info={'fold_f1':[],'train_f1':[],'iters':[]}
def es_split(Xa,ya,seed=0):
    return train_test_split(np.arange(len(ya)),test_size=0.15,stratify=ya,random_state=seed)
def f1(yt,P): return f1_score(yt,P.argmax(1) if P.ndim==2 else np.clip(np.rint(P),0,15).astype(int),average='macro')
for k,(i,j,Xa,Xb,Xt) in enumerate(data):
    ya=y[i]; a,b=es_split(Xa,ya,k)
    if nome=='lgb_clf':
        import lightgbm as lgb
        m=lgb.LGBMClassifier(n_estimators=3000,learning_rate=0.03,num_leaves=31,min_child_samples=25,colsample_bytree=0.35,
            subsample=0.8,subsample_freq=1,reg_lambda=2.0,class_weight='balanced',verbose=-1,n_jobs=2,random_state=k)
        m.fit(Xa.iloc[a],ya[a],eval_set=[(Xa.iloc[b],ya[b])],callbacks=[lgb.early_stopping(150,verbose=False)])
        pb,pt,ptr=m.predict_proba(Xb),m.predict_proba(Xt),m.predict_proba(Xa.iloc[a]); it=m.best_iteration_
    elif nome in ('lgb_r1','lgb_r2'):
        import lightgbm as lgb
        P=dict(lgb_r1=dict(num_leaves=15,max_depth=6,min_child_samples=60,reg_lambda=10,reg_alpha=1,colsample_bytree=0.3,subsample=0.7),
               lgb_r2=dict(num_leaves=7,max_depth=4,min_child_samples=120,reg_lambda=30,reg_alpha=5,colsample_bytree=0.25,subsample=0.6))[nome]
        m=lgb.LGBMClassifier(n_estimators=5000,learning_rate=0.03,subsample_freq=1,min_split_gain=0.01,class_weight='balanced',
            verbose=-1,n_jobs=2,random_state=k,**P)
        m.fit(Xa.iloc[a],ya[a],eval_set=[(Xa.iloc[b],ya[b])],callbacks=[lgb.early_stopping(150,verbose=False)])
        pb,pt,ptr=m.predict_proba(Xb),m.predict_proba(Xt),m.predict_proba(Xa.iloc[a]); it=m.best_iteration_
    elif nome=='xgb_clf':
        import xgboost as xgb
        m=xgb.XGBClassifier(n_estimators=3000,learning_rate=0.05,max_depth=4,min_child_weight=5,subsample=0.75,colsample_bytree=0.3,
            reg_lambda=5.0,reg_alpha=0.5,tree_method='hist',n_jobs=2,random_state=k,early_stopping_rounds=150,eval_metric='mlogloss')
        m.fit(Xa.iloc[a],ya[a],sample_weight=compute_sample_weight('balanced',ya[a]),eval_set=[(Xa.iloc[b],ya[b])],verbose=False)
        pb,pt,ptr=m.predict_proba(Xb),m.predict_proba(Xt),m.predict_proba(Xa.iloc[a]); it=m.best_iteration
    elif nome=='cat_clf':
        from catboost import CatBoostClassifier, Pool
        cc=[c for c in Xa.columns if str(Xa[c].dtype)=='category']
        fix=lambda X: X.assign(**{c:X[c].astype(str) for c in cc})
        A,B,Tt=fix(Xa),fix(Xb),fix(Xt)
        m=CatBoostClassifier(loss_function='MultiClass',iterations=3000,learning_rate=0.08,depth=6,l2_leaf_reg=5,
            auto_class_weights='Balanced',thread_count=2,random_seed=k,verbose=0,od_type='Iter',od_wait=150)
        m.fit(Pool(A.iloc[a],ya[a],cat_features=cc),eval_set=Pool(A.iloc[b],ya[b],cat_features=cc),use_best_model=True)
        pb,pt,ptr=m.predict_proba(B),m.predict_proba(Tt),m.predict_proba(A.iloc[a]); it=m.get_best_iteration()
    elif nome=='lgb_reg':
        import lightgbm as lgb
        m=lgb.LGBMRegressor(n_estimators=4000,learning_rate=0.03,num_leaves=31,min_child_samples=25,colsample_bytree=0.35,
            subsample=0.8,subsample_freq=1,reg_lambda=2.0,verbose=-1,n_jobs=2,random_state=k)
        m.fit(Xa.iloc[a],ya[a],sample_weight=compute_sample_weight('balanced',ya[a]),eval_set=[(Xa.iloc[b],ya[b])],callbacks=[lgb.early_stopping(150,verbose=False)])
        pb,pt,ptr=m.predict(Xb),m.predict(Xt),m.predict(Xa.iloc[a]); it=m.best_iteration_
    elif nome in ('lgb_ord','lgb_ordw','lgb_ordw2') or nome.startswith('lgbT'):
        import lightgbm as lgb
        gt=lambda X: np.zeros((len(X),15))
        Gb,Gt,Gtr=gt(Xb),gt(Xt),gt(Xa.iloc[a]); its=[]
        for c in range(15):
            yy=(ya>c).astype(int)
            import os, json as _j
            PP=dict(n_estimators=1500,learning_rate=0.08,num_leaves=15,min_child_samples=40,colsample_bytree=0.3,
                subsample=0.8,subsample_freq=1,reg_lambda=2.0,verbose=-1,n_jobs=2,random_state=k)
            PP.update(_j.loads(os.environ.get('PARAMS','{}')))
            m=lgb.LGBMClassifier(**PP)
            sw=None
            if nome!='lgb_ord' and not nome.startswith('lgbT'):
                cw=compute_sample_weight('balanced',ya)
                sw=(cw**(1.0 if nome=='lgb_ordw' else 0.5))[a]
            if nome.startswith('lgbT'): sw=(compute_sample_weight('balanced',ya)**0.5)[a]
            m.fit(Xa.iloc[a],yy[a],sample_weight=sw,eval_set=[(Xa.iloc[b],yy[b])],callbacks=[lgb.early_stopping(100,verbose=False)])
            Gb[:,c],Gt[:,c],Gtr[:,c]=m.predict_proba(Xb)[:,1],m.predict_proba(Xt)[:,1],m.predict_proba(Xa.iloc[a])[:,1]; its.append(m.best_iteration_)
        def toP(G):
            G=np.minimum.accumulate(G,axis=1)  # monotonia P(y>k) decrescente
            c=np.hstack([np.ones((len(G),1)),G,np.zeros((len(G),1))]); return np.clip(c[:,:-1]-c[:,1:],1e-6,1)
        pb,pt,ptr=toP(Gb),toP(Gt),toP(Gtr); it=int(np.mean(its))
    elif nome in ('xgb_ord','xgb_ordw2'):
        import xgboost as xgb
        G=[np.zeros((len(Xb),15)),np.zeros((len(Xt),15)),np.zeros((len(a),15))]; its=[]
        for c in range(15):
            yy=(ya>c).astype(int)
            m=xgb.XGBClassifier(n_estimators=800,learning_rate=0.12,max_depth=4,min_child_weight=5,subsample=0.75,colsample_bytree=0.25,
                reg_lambda=5.0,tree_method='hist',max_bin=128,n_jobs=2,random_state=k,early_stopping_rounds=50,eval_metric='logloss')
            sw=(compute_sample_weight('balanced',ya)**0.5)[a] if nome=='xgb_ordw2' else None
            if nome.startswith('lgbT'): sw=(compute_sample_weight('balanced',ya)**0.5)[a]
            m.fit(Xa.iloc[a],yy[a],sample_weight=sw,eval_set=[(Xa.iloc[b],yy[b])],verbose=False)
            for g,X in zip(G,[Xb,Xt,Xa.iloc[a]]): g[:,c]=m.predict_proba(X)[:,1]
            its.append(m.best_iteration)
        def toP(G):
            G=np.minimum.accumulate(G,axis=1); c=np.hstack([np.ones((len(G),1)),G,np.zeros((len(G),1))]); return np.clip(c[:,:-1]-c[:,1:],1e-6,1)
        pb,pt,ptr=[toP(g) for g in G]; it=int(np.mean(its))
    elif nome=='hgb':
        from sklearn.ensemble import HistGradientBoostingClassifier
        m=HistGradientBoostingClassifier(learning_rate=0.1,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.0,
            max_iter=1000,early_stopping=True,validation_fraction=None,n_iter_no_change=30,scoring='loss',
            class_weight='balanced',random_state=k)
        # early stopping no conjunto interno b (passado como validação manual)
        m.set_params(early_stopping=False,max_iter=1)
        import copy
        best,bi,cur=1e9,0,None
        mm=HistGradientBoostingClassifier(learning_rate=0.1,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.0,
            max_iter=400,early_stopping=False,class_weight='balanced',random_state=k).fit(Xa.iloc[a],ya[a])
        from sklearn.metrics import log_loss
        losses=[log_loss(ya[b],p,labels=range(16)) for p in mm.staged_predict_proba(Xa.iloc[b])]
        bi=int(np.argmin(losses))+1
        m=HistGradientBoostingClassifier(learning_rate=0.1,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.0,
            max_iter=bi,early_stopping=False,class_weight='balanced',random_state=k).fit(Xa.iloc[a],ya[a])
        pb,pt,ptr=m.predict_proba(Xb),m.predict_proba(Xt),m.predict_proba(Xa.iloc[a]); it=bi
    elif nome=='mlp':
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        from sklearn.neural_network import MLPClassifier
        # sobreamostragem simples para equilibrar classes (só no treino do fold)
        rng=np.random.default_rng(k); idx=a
        cnt=np.bincount(ya[a],minlength=K); tgt=cnt.max()
        idx=np.concatenate([rng.choice(a[ya[a]==c],tgt,replace=True) for c in range(K)])
        m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(256,64),alpha=3e-3,learning_rate_init=5e-4,batch_size=256,max_iter=60,
                          early_stopping=True,validation_fraction=0.15,n_iter_no_change=6,random_state=k))
        m.fit(Xa.iloc[idx],ya[idx])
        pb,pt,ptr=m.predict_proba(Xb),m.predict_proba(Xt),m.predict_proba(Xa.iloc[a]); it=m[-1].n_iter_
    elif nome=='lgb_blocos':
        import lightgbm as lgb
        pb=np.zeros((len(Xb),K)); pt=np.zeros((len(Xt),K)); ptr=np.zeros((len(a),K)); its=[]
        ga=Xa.porta_55_mais.values==1
        for msk_blk in [~ga, ga]:
            aa=np.intersect1d(a,np.where(msk_blk)[0]); bb=np.intersect1d(b,np.where(msk_blk)[0])
            m=lgb.LGBMClassifier(n_estimators=3000,learning_rate=0.03,num_leaves=31,min_child_samples=25,colsample_bytree=0.35,
                subsample=0.8,subsample_freq=1,reg_lambda=2.0,class_weight='balanced',verbose=-1,n_jobs=2,random_state=k)
            m.fit(Xa.iloc[aa],ya[aa],eval_set=[(Xa.iloc[bb],ya[bb])],callbacks=[lgb.early_stopping(150,verbose=False)])
            its.append(m.best_iteration_); cl=m.classes_
            for X,P,mask in [(Xb,pb,Xb.porta_55_mais.values==(1 if msk_blk is ga else 0)),(Xt,pt,Xt.porta_55_mais.values==(1 if msk_blk is ga else 0))]:
                P[np.ix_(mask,cl)]=m.predict_proba(X[mask])
            ma=msk_blk[a]; ptr[np.ix_(ma,cl)]=m.predict_proba(Xa.iloc[a][ma])
        it=its
    oof[j]=pb; tst = pt/5 if tst is None else tst+pt/5
    info['fold_f1'].append(round(f1(y[j],pb),4)); info['train_f1'].append(round(f1(ya[a],ptr),4)); info['iters'].append(it)
    print(nome,k,info['fold_f1'][-1],'treino',info['train_f1'][-1],'it',it,round(time.time()-T0),'s',flush=True)
info['oof_f1']=round(f1(y,oof),4); info['fold_std']=round(float(np.std(info['fold_f1'])),4)
info['gap_treino_oof']=round(float(np.mean(info['train_f1'])-info['oof_f1']),4)
np.save(f'outputs/modelos/oof_{nome}{SUF}.npy',oof); np.save(f'outputs/modelos/test_{nome}{SUF}.npy',tst)
json.dump(info,open(f'outputs/modelos/info_{nome}{SUF}.json','w'),default=str)
print('FINAL',json.dumps(info,default=str))
