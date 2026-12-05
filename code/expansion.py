import numpy as np
from scipy.special import digamma
from scipy.stats import norm
s=0.6;h=0.05
rng=np.random.default_rng(21); R=40000
def lqd(X,u):
    a=np.quantile(X,u+h,axis=1,method='hazen'); b=np.quantile(X,u-h,axis=1,method='hazen'); return np.log((a-b)/(2*h))
for N in (150,750):
  X=rng.normal(0,s,(R,N))
  for u in (0.5,0.85):
    z=norm.ppf(u);phi=norm.pdf(z); l1=z/phi; l2=(1+z*z)/phi**2
    true=np.log(s/phi); k=2*N*h
    samp=digamma(k)-digamma(N+1)-np.log(2*h); pos=(0.5-u)*l1/(N+1); curv=0.5*u*(1-u)*l2/(N+1)
    smooth=np.log(s*(norm.ppf(u+h)-norm.ppf(u-h))/(2*h))-true
    mc=lqd(X,u).mean()-true; se=lqd(X,u).std()/np.sqrt(R)
    print(f"N={N} u={u}: psi(k)-logk {digamma(k)-np.log(k):+.4f} | sampling {samp:+.4f} position {pos:+.4f} curvature {curv:+.4f} smoothing {smooth:+.4f} | total {samp+pos+curv+smooth:+.4f} | MC {mc:+.4f} ({se:.4f})")
