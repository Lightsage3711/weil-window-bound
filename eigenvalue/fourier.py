import mpmath as mp, sys, time
def vm(n):
    for p in range(2,n+1):
        if n%p==0:
            m=n
            while m%p==0: m//=p
            return mp.log(p) if m==1 else None
def Icos(al,be,a,b):
    if al==0: return (b-a)*mp.cos(be)
    return (mp.sin(al*b+be)-mp.sin(al*a+be))/al
def build(lam,N,deg=4):
    h=mp.log(lam); L=2*h; k=[mp.pi*2*n/L for n in range(N+1)]
    K=N+1
    def G(s):
        a=-h; b=h-s; M=mp.matrix(K,K)
        for i in range(K):
            for j in range(i,K):
                v=(Icos(k[i]-k[j],-k[j]*s,a,b)+Icos(k[i]+k[j],k[j]*s,a,b))/2
                M[i,j]=v; M[j,i]=v
        return M
    half=mp.mpf(1)/2
    pole=[2*(-1)**n*half*mp.sinh(half*h)/(half**2+k[n]**2) for n in range(K)]
    G0=G(mp.mpf(0)); M=mp.matrix(K,K)
    for i in range(K):
        for j in range(K): M[i,j]=2*pole[i]*pole[j]-(mp.log(mp.pi)+mp.euler+mp.log(1-mp.exp(-2*L)))*G0[i,j]
    gl=mp.calculus.quadrature.GaussLegendre(mp.mp); pts=gl.calc_nodes(deg,mp.mp.prec)
    nseg=2*N+6
    for m in range(nseg):
        a=L*m/nseg; b=L*(m+1)/nseg
        for (x,wt) in pts:
            u=(b-a)/2*x+(a+b)/2; wu=wt*(b-a)/2; Gu=G(u); den=1-mp.exp(-2*u); e2=mp.exp(-2*u); eh=mp.exp(-u/2)
            for i in range(K):
                for j in range(i,K):
                    v=2*wu*(e2*G0[i,j]-eh*Gu[i,j])/den
                    M[i,j]+=v
                    if j!=i: M[j,i]+=v
    n=2
    while mp.log(n)<=L:
        lv=vm(n)
        if lv is not None:
            Gn=G(mp.log(n)); f=2*lv/mp.sqrt(n)
            for i in range(K):
                for j in range(K): M[i,j]-=f*Gn[i,j]
        n+=1
    return M,k,h
def xihat(r,xi,k,h):
    s=0
    for n,kn in enumerate(k):
        t=0
        for kk in (kn,-kn):
            d=r-kk
            t+= h if d==0 else mp.sin(d*h)/d
        s+=xi[n]*t
    return s
def run(lam,N,dps=40,nz=6):
    mp.mp.dps=dps; lam=mp.mpf(lam)
    Z=[mp.zetazero(j).imag for j in range(1,nz+1)]
    t0=time.time(); M,k,h=build(mp.mpf(lam),N); E,Q=mp.eigsy(M)
    i0=min(range(N+1),key=lambda i:E[i]); xi=[Q[n,i0] for n in range(N+1)]
    errs=[]
    for z in Z:
        try: r=mp.findroot(lambda r: xihat(r,xi,k,h), z); errs.append(abs(r-z))
        except Exception: errs.append(None)
    print(f'lambda={mp.nstr(mp.mpf(lam),4)} N={N} dps={dps}: min eig {mp.nstr(E[i0],3)}  errors '+', '.join('none' if e is None else mp.nstr(e,2) for e in errs)+f'  ({time.time()-t0:.0f}s)',flush=True)
if __name__=='__main__':
    mp.mp.dps=int(sys.argv[3]) if len(sys.argv)>3 else 40
    lam=mp.sqrt(mp.mpf(sys.argv[1][1:])) if sys.argv[1].startswith('r') else mp.mpf(sys.argv[1]); 
    for N in map(int,sys.argv[2].split(',')): run(lam,N,int(sys.argv[3]) if len(sys.argv)>3 else 40)
