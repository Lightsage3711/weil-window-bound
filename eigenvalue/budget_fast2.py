import sys,time; sys.path.insert(0,'.')
import mpmath as mp, numpy as np, json; import fast2 as fast
lam=float(sys.argv[1]); N=int(sys.argv[2]); nz=int(sys.argv[3]); Tmax=float(sys.argv[4]); dps=int(sys.argv[5])
deg=int(sys.argv[6]) if len(sys.argv)>6 else 4
t0=time.time()
mp.mp.dps=50; Z=[mp.zetazero(j).imag for j in range(1,nz+1)]
mp.mp.dps=dps
M,k,h=fast.build(mp.mpf(lam),N,deg); e,xi=fast.darkest(M,4)
print(f'built+eig {time.time()-t0:.0f}s  darkest eig {mp.nstr(e,5)}',flush=True)
f=lambda r: fast.xihat(r,xi,k,h)
grid=np.arange(0.5,Tmax,0.05); vals=[f(mp.mpf(r)) for r in grid]
roots=[]
for a,b,fa,fb in zip(grid,grid[1:],vals,vals[1:]):
    if fa*fb<0: roots.append(mp.findroot(f,(mp.mpf(a),mp.mpf(b)),solver='anderson'))
x=lam**2
print(f'lambda={lam} primes<={x:.0f} N={N} dps={dps}  rule 11.6x = {11.6*x:.0f}  transform zeros below {Tmax}: {len(roots)}  ({time.time()-t0:.0f}s)')
out=[]
for j,z in enumerate(Z,1):
    d=min(abs(r-z) for r in roots)
    out.append((float(z),float(d))); print(f'  zero {j:3d} at {float(z):7.2f}: error {mp.nstr(d,2)}')
extra=[float(r) for r in roots if min(abs(r-z) for z in Z)>0.05 and r<Z[-1]]
print('extra fringes:',[round(e,2) for e in extra])
json.dump({'zeros':out,'extra':extra,'eig':str(e),'xi':[str(v) for v in xi]},open(f'run_l{lam}_N{N}_d{dps}_g{deg}.json','w'))
