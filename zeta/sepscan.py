import numpy as np, json
exec(open('lookahead.py').read().split("for lam in")[0])
for lam in (6.5,7.0,7.5):
    R,h,locked,q=targets(lam,12090); dR=np.diff(locked).min(); s0=np.pi/(4*h)
    for sep in (s0, min(s0,dR), dR/2):
        g=greedy(q,locked[-1],sep); b=beam(q,locked[-1],sep)
        print(f"lam={lam}: sep={sep:.3f} (pi/4h={s0:.3f}, delta_R={dR:.3f}) greedy max|U|={g[0]:6.2f} fb={g[2]:2d} | look-ahead max|U|={b[0]:5.2f} D={b[1]:.2f}")
