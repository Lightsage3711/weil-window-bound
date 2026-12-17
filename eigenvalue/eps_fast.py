import sys,time,json; sys.path.insert(0,'.')
import mpmath as mp, fast2 as fast, fast3
lam=float(sys.argv[1]); N=int(sys.argv[2]); dps=int(sys.argv[3]); deg=int(sys.argv[4])
mp.mp.dps=dps; t0=time.time()
M,k,h=fast3.build(mp.mpf(lam),N,deg); print('built',round(time.time()-t0),flush=True)
e,xi=fast.darkest(M,4); H=mp.log(lam)
leps=mp.log(e*mp.fsum(v*v for v in xi)/(2*H*xi[0]**2+H*mp.fsum(v*v for v in xi[1:])))
print(f'lambda={lam} N={N} dps={dps} deg={deg}: log eps1 = {mp.nstr(leps,12)}  ({time.time()-t0:.0f}s)',flush=True)
json.dump({'lam':lam,'N':N,'dps':dps,'deg':deg,'leps':str(leps),'eig':str(e),'xi':[str(v) for v in xi]},open(f'epsF_l{lam}_N{N}_d{dps}_g{deg}.json','w'))
