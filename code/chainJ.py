import numpy as np
exec(open('rdtrend.py').read().split("Nh=600")[0])
Nh=400
for rho,d0 in ((0.2,0),(0.5,0),(0.5,0.3),(0.8,0),(0.8,0.6)):
    f=(np.arange(2*Nh)>=Nh).astype(float); J=1/(1-rho)
    ys=[np.linalg.solve(np.eye(2*Nh)-rho*chainW(Nh,d),f) for d in (d0,1.0)]
    o=[ (rd(ys[1],Nh,h)-rd(ys[0],Nh,h))/J for h in (3,10,40)]
    o0=[ (rd(ys[1],Nh,h)-rd(ys[0],Nh,h))/rd(ys[0],Nh,h) for h in (3,10,40)]
    print(rho,d0,' J-normalised',np.round(o,3),' old (J0RD)',np.round(o0,3))
