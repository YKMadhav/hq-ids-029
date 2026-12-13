"""Shared helpers: build the 4-qubit circuit used by the trained hybrid and turn measured counts into <Z> values."""
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ParameterVector

def load_inputs(path='hw_inputs.npz'):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}

def build_circuit(weights):
    """AngleEmbedding(RY) -> [RY layer, CNOT chain] x reps -> RY layer, then measure every qubit in the Z basis.
    weights has shape (reps+1, nq). The nq data angles are circuit parameters, so one transpile serves all flows."""
    L, nq = weights.shape; reps = L - 1
    x = ParameterVector('x', nq); q = QuantumRegister(nq, 'q'); c = ClassicalRegister(nq, 'c'); qc = QuantumCircuit(q, c)
    for i in range(nq): qc.ry(x[i], i)
    for l in range(L):
        for i in range(nq): qc.ry(float(weights[l, i]), i)
        if l < reps:
            for i in range(nq - 1): qc.cx(i, i + 1)
    qc.measure(q, c)
    return qc

def z_from_counts(counts, nq=4):
    """<Z_i> = P(bit i = 0) - P(bit i = 1). In Qiskit bitstrings qubit 0 is the RIGHTMOST character."""
    n = sum(counts.values()); z = np.zeros(nq)
    for key, v in counts.items():
        key = key.replace(' ', '')
        for i in range(nq): z[i] += v * (1.0 if key[-1 - i] == '0' else -1.0)
    return z / n

def scores_from_z(z, head_W, head_b):
    logits = z @ head_W.T + head_b; e = np.exp(logits - logits.max(1, keepdims=True)); return (e / e.sum(1, keepdims=True))[:, 1]
