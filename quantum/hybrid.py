"""Exact 4-qubit statevector simulator in torch (real amplitudes: RY + CNOT only) and the hybrid IDS models.
Circuit = AngleEmbedding(RY) then RealAmplitudes(reps=2): RY layer, CNOT chain, RY layer, CNOT chain, RY layer (12 params).
Output = <Z_q> for q=0..3. Wire 0 is the most significant bit (PennyLane convention)."""
import numpy as np, torch, torch.nn as nn
NQ, REPS = 4, 2
_idx = np.arange(2 ** NQ); _bits = ((_idx[:, None] >> (NQ - 1 - np.arange(NQ))) & 1)          # (16,4), wire 0 = MSB
def _cnot_perm(c, t): out = _idx.copy(); m = _bits[:, c] == 1; out[m] = _idx[m] ^ (1 << (NQ - 1 - t)); return torch.tensor(out)
PERMS = [_cnot_perm(q, q + 1) for q in range(NQ - 1)]
ZSIGN = torch.tensor(1.0 - 2.0 * _bits, dtype=torch.float32)                                       # (16,4): +1 for |0>, -1 for |1>
def _ry(state, q, theta):                                                                          # state (B,2,2,2,2); theta scalar tensor
    c, s = torch.cos(theta / 2), torch.sin(theta / 2); S = torch.movedim(state, q + 1, -1)
    a, b = S[..., 0], S[..., 1]; S = torch.stack([c * a - s * b, s * a + c * b], -1); return torch.movedim(S, -1, q + 1)
def circuit(x, w):                                                                                 # x (B,4) angles, w (REPS+1, NQ) -> (B,4) <Z>
    B = x.shape[0]; st = None
    for q in range(NQ):
        v = torch.stack([torch.cos(x[:, q] / 2), torch.sin(x[:, q] / 2)], -1)                      # RY|0>
        st = v if st is None else (st.unsqueeze(-1) * v.view(B, *([1] * (st.dim() - 1)), 2))
    st = st.reshape(B, 2 ** NQ)
    for l in range(REPS + 1):
        S = st.view(B, 2, 2, 2, 2)
        for q in range(NQ): S = _ry(S, q, w[l, q])
        st = S.reshape(B, 2 ** NQ)
        if l < REPS:
            for p in PERMS: st = st[:, p]
    return (st ** 2) @ ZSIGN
class Hybrid(nn.Module):
    """mode: 'full' trainable circuit | 'frozen' fixed random circuit | 'bypass' identity (no circuit, latent straight to head)."""
    def __init__(self, d_in, mode, seed):
        super().__init__(); g = torch.Generator().manual_seed(seed); self.mode = mode
        self.enc = nn.Sequential(nn.Linear(d_in, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, NQ)); self.head = nn.Linear(NQ, 2)
        w0 = (torch.rand(REPS + 1, NQ, generator=g) * 2 - 1) * np.pi
        if mode == 'full': self.w = nn.Parameter(w0)
        else: self.register_buffer('w', w0)
    def forward(self, x):
        z = torch.tanh(self.enc(x)) * np.pi
        h = z / np.pi if self.mode == 'bypass' else circuit(z, self.w)
        return self.head(h)
