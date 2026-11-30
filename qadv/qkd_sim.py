"""Decoy-state BB84 telemetry simulator (see QKD_PREREGISTRATION.md)."""
import numpy as np
NP, MU, NU = 200_000, 0.5, 0.1
ATT = ['intercept', 'blinding', 'pns', 'timeshift']

def _gain(mu, eta, pd): return 1 - np.exp(-mu * eta) + pd

def window(rng, attack=None):
    loss_db = np.clip(8 + rng.normal(0, 1.5), 4, 12); eta = 10 ** (-loss_db / 10) * 0.2
    emis = rng.uniform(0.01, 0.03); pd = rng.uniform(5e-7, 5e-6)
    etaZ = etaX = 1.0; err_add = 0.0; blind = False; pns = 0.0; dbl_scale = 1.0
    if attack == 'intercept':
        f = rng.uniform(0.15, 1.0); err_add = 0.25 * f
    elif attack == 'blinding':
        blind = rng.uniform(0.1, 1.0)   # fraction of clicks forced independent of intensity
    elif attack == 'pns':
        pns = rng.uniform(0.2, 0.8)
    elif attack == 'timeshift':
        d = rng.uniform(0.05, 0.30) * rng.choice([-1, 1]); etaZ, etaX = 1 + d / 2, 1 - d / 2; err_add = rng.uniform(0, 0.01)
    out = {}
    for name, m in (('mu', MU), ('nu', NU)):
        g = _gain(m, eta, pd)
        if pns:   # single-photon yield blocked, multi-photon passes with boosted transmission
            p1 = m * np.exp(-m); pm = 1 - np.exp(-m) - p1
            g = (1 - pns) * g + pns * (pm * min(1.0, eta * 6) + p1 * 0.0 + pd)
        if blind:
            g = (1 - blind) * g + blind * _gain(MU, eta, pd)   # decoy gain pulled toward signal gain
        err = (0.5 * pd + emis * (1 - np.exp(-m * eta))) / g + err_add
        if blind: err = (1 - blind) * err + blind * 0.01
        n = NP // 2
        cz = rng.binomial(n, min(g * etaZ, 0.99)); cx = rng.binomial(n, min(g * etaX, 0.99))
        ez = rng.binomial(cz, min(err, 0.5)); ex = rng.binomial(cx, min(err, 0.5))
        out[name] = (cz, cx, ez, ex)
    cz, cx, ez, ex = out['mu']; nz, nx, nez, nex = out['nu']
    qmu = (cz + cx) / NP; qnu = (nz + nx) / NP
    dbl = rng.binomial(cz + cx, min(0.5 * (eta * MU) ** 2 * 0.1 + pd, 0.2)) / max(cz + cx, 1)
    f = [np.log(qmu), np.log(qnu), qnu / qmu, ez / max(cz, 1), ex / max(cx, 1),
         np.log(max(cz, 1) / max(cx, 1)), dbl, (nez + nex) / max(nz + nx, 1)]
    return np.array(f)

def dataset(rng, n, attacks=ATT, frac_attack=0.5):
    X, y, a = [], [], []
    for i in range(n):
        if rng.rand() < frac_attack:
            at = attacks[rng.randint(len(attacks))]; X.append(window(rng, at)); y.append(1); a.append(at)
        else:
            X.append(window(rng, None)); y.append(0); a.append('benign')
    return np.array(X), np.array(y), np.array(a)
