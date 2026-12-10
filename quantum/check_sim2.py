import numpy as np, torch, pennylane as qml, sys; sys.path.insert(0, '.')
from hybrid2 import circuit
for nq, reps in [(4, 2), (6, 2), (8, 4)]:
    dev = qml.device('default.qubit', wires=nq)
    @qml.qnode(dev)
    def ref(x, w):
        qml.AngleEmbedding(x, wires=range(nq), rotation='Y')
        for l in range(reps + 1):
            for q in range(nq): qml.RY(w[l, q], wires=q)
            if l < reps:
                for q in range(nq - 1): qml.CNOT(wires=[q, q + 1])
        return [qml.expval(qml.PauliZ(q)) for q in range(nq)]
    rng = np.random.RandomState(0); worst = 0
    for _ in range(10):
        x = rng.uniform(-np.pi, np.pi, nq); w = rng.uniform(-np.pi, np.pi, (reps + 1, nq))
        worst = max(worst, np.abs(np.array(ref(x, w)) - circuit(torch.tensor(x[None], dtype=torch.float32), torch.tensor(w, dtype=torch.float32), nq, reps).numpy()[0]).max())
    print(nq, reps, 'max diff', worst); assert worst < 1e-5
