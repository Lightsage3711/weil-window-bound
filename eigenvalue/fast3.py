"""fast2.build with the node sums done in C/MPFR (gsum)."""
import mpmath as mp, subprocess, time
from fourier import vm
import fast2
def build(lam, N, deg=4, nseg=None, verbose=True):
    h = mp.log(lam); L = 2*h; K = N+1; prec = mp.mp.prec
    k = [mp.pi*2*n/L for n in range(K)]
    half = mp.mpf(1)/2
    pole = [2*(-1)**n*half*mp.sinh(half*h)/(half**2+k[n]**2) for n in range(K)]
    G0 = fast2.Gsum([(mp.mpf(0), mp.mpf(1))], k, h)
    gl = mp.calculus.quadrature.GaussLegendre(mp.mp); pts = gl.calc_nodes(deg, prec)
    nseg = nseg or 2*N+6
    lines=[f'{prec} {K} {nseg}', mp.nstr(h, mp.mp.dps+10, strip_zeros=False), str(len(pts))]
    lines += [f'{mp.nstr(x,mp.mp.dps+10,strip_zeros=False)} {mp.nstr(w,mp.mp.dps+10,strip_zeros=False)}' for x,w in pts]
    n=2
    while mp.log(n) <= L:
        lv=vm(n)
        if lv is not None:
            # recover the prime p from Lambda(n)=log p
            p=int(mp.nint(mp.exp(lv))); lines.append(f'{n} {p}')
        n+=1
    lines.append('0 0')
    t0=time.time()
    out=subprocess.run(['./gsum'],input='\n'.join(lines)+'\n',capture_output=True,text=True,check=True).stdout.split('\n')
    if verbose: print(f'  C node sums: {time.time()-t0:.0f}s',flush=True)
    c0=mp.mpf(out[0]); S0=mp.mpf(out[1]); T=[]; D=[]
    for i in range(K):
        a,b=out[2+i].split(); T.append(mp.mpf(a)); D.append(mp.mpf(b))
    A = mp.matrix(K, K); A[0,0]=S0
    for i in range(1,K): A[i,i]=(D[i]-T[i]/k[i])/2
    for i in range(K):
        for j in range(i+1,K):
            sg = -1 if (i+j)%2 else 1
            v = sg*((T[j]-T[i])/(k[i]-k[j]) - (T[i]+T[j])/(k[i]+k[j]))/2
            A[i,j]=v; A[j,i]=v
    cst = c0 - (mp.log(mp.pi)+mp.euler+mp.log(1-mp.exp(-2*L)))
    M = mp.matrix(K, K)
    for i in range(K):
        for j in range(K):
            M[i, j] = 2*pole[i]*pole[j] + cst*G0[i, j] + A[i, j]
    return M, k, h
