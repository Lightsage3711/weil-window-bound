"""Fast version of fourier.build: same matrix, reorganized.
With k_n = 2*pi*n/L and L = 2h, k_n*h = pi*n, so every G(s) depends on s only through
sin(k_i s), cos(k_i s).  Sums over quadrature nodes therefore collapse to per-mode sums."""
import mpmath as mp, sys, time
from fourier import vm

def Gsum(nodes, k, h):
    """sum_u W_u G(u) for list of (u, W_u)."""
    K = len(k)
    T = [mp.mpf(0)]*K; D = [mp.mpf(0)]*K; S0 = mp.mpf(0)
    for u, W in nodes:
        S0 += W*(2*h-u)
        c1, s1 = mp.cos(k[1]*u), mp.sin(k[1]*u)
        c, s = c1, s1; Wd = W*(2*h-u)
        for i in range(1, K):
            T[i] += W*s; D[i] += Wd*c
            c, s = c*c1 - s*s1, s*c1 + c*s1
    M = mp.matrix(K, K)
    M[0, 0] = S0
    for i in range(1, K):
        M[i, i] = (D[i] - T[i]/k[i])/2
    for i in range(K):
        for j in range(i+1, K):
            sg = -1 if (i+j) % 2 else 1
            v = sg*((T[j]-T[i])/(k[i]-k[j]) - (T[i]+T[j])/(k[i]+k[j]))/2
            M[i, j] = v; M[j, i] = v
    return M

def build(lam, N, deg=4, nseg=None):
    h = mp.log(lam); L = 2*h; K = N+1
    k = [mp.pi*2*n/L for n in range(K)]
    half = mp.mpf(1)/2
    pole = [2*(-1)**n*half*mp.sinh(half*h)/(half**2+k[n]**2) for n in range(K)]
    G0 = Gsum([(mp.mpf(0), mp.mpf(1))], k, h)
    gl = mp.calculus.quadrature.GaussLegendre(mp.mp); pts = gl.calc_nodes(deg, mp.mp.prec)
    nseg = nseg or 2*N+6
    c0 = mp.mpf(0); nodes = []
    for m in range(nseg):
        a = L*m/nseg; b = L*(m+1)/nseg
        for (x, wt) in pts:
            u = (b-a)/2*x+(a+b)/2; wu = wt*(b-a)/2; den = 1-mp.exp(-2*u)
            c0 += 2*wu*mp.exp(-2*u)/den
            nodes.append((u, -2*wu*mp.exp(-u/2)/den))
    n = 2
    while mp.log(n) <= L:
        lv = vm(n)
        if lv is not None: nodes.append((mp.log(n), -2*lv/mp.sqrt(n)))
        n += 1
    A = Gsum(nodes, k, h)
    cst = c0 - (mp.log(mp.pi)+mp.euler+mp.log(1-mp.exp(-2*L)))
    M = mp.matrix(K, K)
    for i in range(K):
        for j in range(K):
            M[i, j] = 2*pole[i]*pole[j] + cst*G0[i, j] + A[i, j]
    return M, k, h

def darkest(M, iters=4):
    """Inverse iteration in arb (python-flint) at the current mpmath precision."""
    import flint
    flint.ctx.prec = mp.mp.prec
    K = M.rows
    F = flint.arb_mat([[flint.arb(mp.nstr(M[i, j], mp.mp.dps+5)) for j in range(K)] for i in range(K)])
    x = flint.arb_mat([[1] for _ in range(K)])
    for _ in range(iters):
        y = F.solve(x, algorithm="approx")
        nrm = sum(y[i, 0].mid()**2 for i in range(K)).sqrt().mid()
        x = flint.arb_mat([[y[i, 0].mid()/nrm] for i in range(K)])
    Mx = F*x
    lam0 = sum((x[i, 0]*Mx[i, 0]).mid() for i in range(K))
    return mp.mpf(str(lam0.mid().str(mp.mp.dps, radius=False))), [mp.mpf(x[i, 0].mid().str(mp.mp.dps+5, radius=False)) for i in range(K)]

def xihat(r, xi, k, h):
    # sin((r -+ k_n)h) = (-1)^n sin(rh)
    s = mp.mpf(0)
    for n, kn in enumerate(k):
        sg = -1 if n % 2 else 1
        s += sg*xi[n]*(1/(r-kn) + 1/(r+kn))
    return mp.sin(r*h)*s
