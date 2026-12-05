import numpy as np
def chainW(Nh,delta):
    n=2*Nh; W=np.zeros((n,n))
    for i in range(n):
        for j in (i-1,i+1):
            if 0<=j<n: W[i,j]=delta if ((i<Nh)!=(j<Nh)) else 1.0
    W[0,1]=W[n-1,n-2]=1.0
    return W/W.sum(1,keepdims=True)
def ll_intercept(x,y,h):
    w=np.clip(1-np.abs(x)/h,0,None); m=w>0; X=np.c_[np.ones(m.sum()),x[m]]; Wt=w[m]
    b=np.linalg.lstsq(X*np.sqrt(Wt)[:,None],y[m]*np.sqrt(Wt),rcond=None)[0]; return b[0]
def rd(y,Nh,h):
    j=np.arange(2*Nh); x=(j-Nh)+0.5   # cell centre, border at 0
    r=x>0; return ll_intercept(x[r],y[r],h)-ll_intercept(-x[~r],y[~r],h)
Nh=600; c=0.01
for rho in (0.5,0.8):
  z=(1-np.sqrt(1-rho**2))/rho
  for d0 in (0.0,0.5):
    out=[]
    for h in (3,10,40,160):
        f=c*(np.arange(2*Nh)-Nh+0.5)
        ys=[np.linalg.solve(np.eye(2*Nh)-rho*chainW(Nh,d),f) for d in (d0,1.0)]
        # remove far-field: only the boundary layer matters; use ends far from x=0
        dd=rd(ys[1],Nh,h)-rd(ys[0],Nh,h)
        ref=c*rho*(1-d0)/((1+d0)*(1-rho)*(1-z)*h)
        out.append(f"h={h}: dd {dd:+.5f}  dd*h {dd*h:+.4f} ratio {dd/ref:+.2f}")
    print(f"rho {rho} delta0 {d0}: "+" | ".join(out))
