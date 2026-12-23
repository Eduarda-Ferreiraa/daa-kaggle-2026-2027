exec(open('outputs/modelos/grupos.py').read())
P0=(bo+be+vo+ve)/4
def mask(P):
    P=P.copy(); P[cert]=0; P[cert,9]=1; P[k[None,:]<emin[:,None]]=0; P[(nt==1)[:,None]&(k[None,:]>9)]=0; return P
LP=np.log(mask(P0)+1e-9)
def fit_bias(LPs,ys,iters=3,grid=np.linspace(-0.6,0.6,13)):
    b=np.zeros(16)
    for _ in range(iters):
        for c in range(16):
            best=(-1,0)
            for g in grid:
                bb=b.copy(); bb[c]=g; s=f1_score(ys,(LPs+bb).argmax(1),average='macro')
                if s>best[0]+1e-9: best=(s,g)
            b[c]=best[1]
    return b
pred=np.zeros(len(y),int); fo=[]
for _,j,*_ in data:
    tr=np.setdiff1d(np.arange(len(y)),j); b=fit_bias(LP[tr],y[tr])
    pred[j]=(LP[j]+b).argmax(1); fo.append(round(f1_score(y[j],pred[j],average='macro'),4)); print(np.round(b,2),fo[-1],flush=True)
print('sem ajuste',F(P0)); print('com ajuste (aninhado)',round(f1_score(y,pred,average='macro'),4),fo)
