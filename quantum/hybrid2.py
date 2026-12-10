"""Generalised exact statevector simulator (real amplitudes: RY + CNOT) for nq qubits + hybrid / control models.
Circuit: AngleEmbedding(RY) -> RealAmplitudes(reps): [RY layer, CNOT chain] x reps, RY layer. nq*(reps+1) trainable angles."""
import numpy as np, torch, torch.nn as nn
_C = {}
def tabs(nq):
    if nq not in _C:
        idx = np.arange(2 ** nq); bits = ((idx[:, None] >> (nq - 1 - np.arange(nq))) & 1); perms = []
        for c in range(nq - 1): out = idx.copy(); m = bits[:, c] == 1; out[m] = idx[m] ^ (1 << (nq - 1 - (c + 1))); perms.append(torch.tensor(out))
        _C[nq] = (perms, torch.tensor(1.0 - 2.0 * bits, dtype=torch.float32))
    return _C[nq]
def ry(S, q, theta, nq):                                   # S (B,2,..,2); theta scalar or (B,)
    if theta.dim() == 1: theta = theta.view(-1, *([1] * (nq - 1)))
    c, s = torch.cos(theta / 2), torch.sin(theta / 2); S = torch.movedim(S, q + 1, -1); a, b = S[..., 0], S[..., 1]
    return torch.movedim(torch.stack([c * a - s * b, s * a + c * b], -1), -1, q + 1)
def product_state(x):
    B, nq = x.shape; st = None
    for q in range(nq):
        v = torch.stack([torch.cos(x[:, q] / 2), torch.sin(x[:, q] / 2)], -1); st = v if st is None else st.unsqueeze(-1) * v.view(B, *([1] * (st.dim() - 1)), 2)
    return st.reshape(B, 2 ** nq)
def circuit(x, w, nq, reps):
    perms, zs = tabs(nq); B = x.shape[0]; st = product_state(x)
    for l in range(reps + 1):
        S = st.view(B, *([2] * nq))
        for q in range(nq): S = ry(S, q, w[l, q], nq)
        st = S.reshape(B, 2 ** nq)
        if l < reps:
            for p in perms: st = st[:, p]
    return (st ** 2) @ zs
def feature_state(x, reps):                               # data re-uploading real-amplitude feature map for kernels
    B, nq = x.shape; perms, _ = tabs(nq); st = product_state(x)
    for r in range(reps):
        for p in perms: st = st[:, p]
        S = st.view(B, *([2] * nq))
        for q in range(nq): S = ry(S, q, x[:, q], nq)
        st = S.reshape(B, 2 ** nq)
    return st
def classical_layer(z, w, reps):                          # parameter-matched classical control: same shape, cos non-linearity, fixed mixing
    h = z
    for l in range(reps + 1):
        h = torch.cos(h + w[l])
        if l < reps: h = h + torch.roll(h, 1, 1)
    return h
class Hybrid2(nn.Module):
    """mode: full | frozen | bypass | classical (param-matched classical layer) | mlp (classical 4->8->2 head)."""
    def __init__(self, d_in, mode, seed, nq=4, reps=2):
        super().__init__(); g = torch.Generator().manual_seed(seed); self.mode, self.nq, self.reps = mode, nq, reps
        self.enc = nn.Sequential(nn.Linear(d_in, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, nq))
        self.head = nn.Sequential(nn.Linear(nq, 8), nn.ReLU(), nn.Linear(8, 2)) if mode == 'mlp' else nn.Linear(nq, 2)
        w0 = (torch.rand(reps + 1, nq, generator=g) * 2 - 1) * np.pi
        if mode in ('full', 'classical'): self.w = nn.Parameter(w0)
        else: self.register_buffer('w', w0)
    def latent(self, x): return torch.tanh(self.enc(x)) * np.pi
    def forward(self, x):
        z = self.latent(x)
        if self.mode in ('bypass', 'mlp'): h = z / np.pi
        elif self.mode == 'classical': h = classical_layer(z, self.w, self.reps)
        else: h = circuit(z, self.w, self.nq, self.reps)
        return self.head(h)
