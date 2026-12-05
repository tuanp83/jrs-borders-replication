import numpy as np, json
rng=np.random.default_rng(4); delta=0.6; out=[]
def gam(mean,relvar,size):  # positive, unbiased in levels, given relative variance
    k=1/relvar; return rng.gamma(k,mean/k,size)
for S in (20,100):
  for Lmin,Lmax in ((3,10),(10,40)):
    res={k:[] for k in ('mean of ratios','ratio of sums','log-IVW','log-IVW, bias-corrected')}
    for r in range(4000):
        L=rng.integers(Lmin,Lmax+1,S); Lam=np.exp(rng.normal(0,0.5,S))
        v1=0.5/L; v0=0.5*(2-delta)/L
        w0=gam(Lam*delta,v0,S); w1=gam(Lam,v1,S)
        lam=np.log(w0)-np.log(w1); vs=v0+v1; wt=1/vs; corr=(v0-v1)/2
        res['mean of ratios'].append(np.mean(w0/w1)); res['ratio of sums'].append(w0.sum()/w1.sum())
        res['log-IVW'].append(np.exp(np.sum(wt*lam)/wt.sum()))
        res['log-IVW, bias-corrected'].append(np.exp(np.sum(wt*(lam+corr))/wt.sum()))
    for k,v in res.items():
        v=np.array(v); out.append((S,Lmin,Lmax,k,v.mean()-delta,np.sqrt(np.mean((v-delta)**2))))
        print(f"S={S:3d} {Lmin}-{Lmax}: {k:24s} bias {v.mean()-delta:+.4f} RMSE {np.sqrt(np.mean((v-delta)**2)):.4f}")
json.dump(out,open('m4mc_v4.json','w'))
