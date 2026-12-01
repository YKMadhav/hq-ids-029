"""Exact (quadrature) Helstrom bound H(N), best non-adaptive single-copy bound C(N), and trained VQC error
for the quantum-state link-monitoring task. See PREREGISTRATION.md."""
import sys, itertools, math, json, numpy as np, pandas as pd, torch
torch.set_num_threads(2)
D_MAX, P_MAX, F_LO, F_HI = 0.30, 0.15, 0.05, 0.30     # fixed a priori (PREREGISTRATION.md)

def mid(a, b, n): return a + (np.arange(n) + 0.5) * (b - a) / n

def prior(G=1, dmax=D_MAX, pmax=P_MAX, flo=F_LO, fhi=F_HI):
    """Return Bloch (x,z) and weights for the two classes (quadrature, equal weight per node)."""
    nd, npp, nf = 40 * G, 30 * G, 30 * G
    d, p, f = mid(0, dmax, nd), mid(0, pmax, npp), mid(flo, fhi, nf)
    D, P = np.meshgrid(d, p, indexing='ij')
    clean = np.stack([((1 - P) * np.cos(D)).ravel(), ((1 - P) * np.sin(D)).ravel()], 1)
    D3, P3, F3 = np.meshgrid(d, p, f, indexing='ij')
    att = np.stack([((1 - F3) * (1 - P3) * np.cos(D3)).ravel(), ((1 - P3) * np.sin(D3)).ravel()], 1)
    return clean, att

def rho_pow(xz, N, chunk=20000):
    """mean over states of rho^{(x)N}, rho=(I + xX + zZ)/2 (real)."""
    I2, X, Z = np.eye(2), np.array([[0, 1], [1, 0]]), np.diag([1., -1.]); acc = np.zeros((2 ** N, 2 ** N))
    for i in range(0, len(xz), chunk):
        c = xz[i:i + chunk]; r = 0.5 * (I2[None] + c[:, 0, None, None] * X[None] + c[:, 1, None, None] * Z[None]); R = r
        for _ in range(N - 1):
            R = np.einsum('sab,scd->sacbd', R, r).reshape(len(c), R.shape[1] * 2, R.shape[2] * 2)
        acc += R.sum(0)
    return acc / len(xz)

def helstrom(r0, r1):
    ev = np.linalg.eigvalsh(r0 - r1); return 0.5 * (1 - 0.5 * np.abs(ev).sum())

def classical_bound(clean, att, N, axes=8):
    ang = np.arange(axes) * np.pi / axes; best = (1.0, None)
    pc = lambda xz: np.clip(0.5 * (1 + xz[:, 0, None] * np.cos(ang)[None] + xz[:, 1, None] * np.sin(ang)[None]), 0, 1)  # (S,axes)
    Pc, Pa = pc(clean), pc(att)
    for alloc in itertools.combinations_with_replacement(range(axes), N):
        m = np.bincount(alloc, minlength=axes); used = [a for a in range(axes) if m[a] > 0]
        L = []
        for P in (Pc, Pa):
            tab = None
            for a in used:
                k = np.arange(m[a] + 1); comb = np.array([math.comb(m[a], int(kk)) for kk in k])
                pm = comb[None] * P[:, a, None] ** k[None] * (1 - P[:, a, None]) ** (m[a] - k)[None]   # (S, m_a+1)
                tab = pm if tab is None else (tab[:, :, None] * pm[:, None, :]).reshape(len(P), -1)
            L.append(tab.mean(0))
        err = 0.5 * np.minimum(L[0], L[1]).sum()
        if err < best[0]: best = (err, tuple(int(x) for x in m))
    return best

def vqc_error(r0, r1, N, L, restarts=10, steps=500, seed=0, return_theta=False):
    dim = 2 ** N; R0, R1 = (torch.tensor(r, dtype=torch.cfloat) for r in (r0, r1))
    idx = torch.arange(dim); pi1 = torch.diag(((idx >> (N - 1)) & 1).to(torch.cfloat))   # qubit 0 (MSB) = 1
    def ry(a): c, s = torch.cos(a / 2), torch.sin(a / 2); return torch.stack([torch.stack([c, -s]), torch.stack([s, c])]).to(torch.cfloat)
    def rz(a): e = torch.exp(-0.5j * a); z = torch.zeros_like(e); return torch.stack([torch.stack([e, z]), torch.stack([z, e.conj()])])
    cn = []
    for q in range(N - 1):
        M = torch.zeros(dim, dim, dtype=torch.cfloat)
        for b in range(dim):
            bits = [(b >> (N - 1 - k)) & 1 for k in range(N)]; bits[q + 1] ^= bits[q]; o = sum(v << (N - 1 - k) for k, v in enumerate(bits)); M[o, b] = 1
        cn.append(M)
    def U(th):
        u = torch.eye(dim, dtype=torch.cfloat)
        for l in range(L):
            ks = None
            for q in range(N):
                g = rz(th[l, q, 1]) @ ry(th[l, q, 0]); ks = g if ks is None else torch.kron(ks, g)
            u = ks @ u
            for M in cn: u = M @ u
        return u
    best = 1.0; best_th = None; g = torch.Generator().manual_seed(seed)
    for r in range(restarts):
        th = (torch.rand(L, N, 2, generator=g) * 2 * math.pi).requires_grad_(); opt = torch.optim.Adam([th], lr=0.05)
        for s in range(steps):
            opt.zero_grad(); u = U(th)
            p0 = torch.real(torch.trace(pi1 @ u @ R0 @ u.conj().T)); p1 = torch.real(torch.trace(pi1 @ u @ R1 @ u.conj().T))
            loss = 0.5 * (p0 + 1 - p1); loss.backward(); opt.step()
        if float(loss) < best: best, best_th = float(loss), th.detach().numpy().tolist()
    return (best, best_th) if return_theta else best

def main(G=1, Ns=(2, 3, 4), Ls=(1, 2, 3, 4), out='results/qadv/qstate_bounds.csv', **kw):
    clean, att = prior(G, **kw); rows = []
    for N in Ns:
        r0, r1 = rho_pow(clean, N), rho_pow(att, N); H = helstrom(r0, r1); C, alloc = classical_bound(clean, att, N)
        row = dict(G=G, N=N, helstrom=H, classical=C, alloc=str(alloc), gap=C - H, **{f'vqc_L{l}': vqc_error(r0, r1, N, l) for l in Ls})
        rows.append(row); print(row, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False); return pd.DataFrame(rows)

if __name__ == '__main__':
    main(G=int(sys.argv[1]) if len(sys.argv) > 1 else 1, out=sys.argv[2] if len(sys.argv) > 2 else 'results/qadv/qstate_bounds.csv')
