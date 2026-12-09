import numpy as np, torch, pennylane as qml, sys; sys.path.insert(0, '.')
from hybrid import circuit
dev = qml.device('default.qubit', wires=4)
@qml.qnode(dev)
def ref(x, w):
    qml.AngleEmbedding(x, wires=range(4), rotation='Y')
    for l in range(3):
        for q in range(4): qml.RY(w[l, q], wires=q)
        if l < 2:
            for q in range(3): qml.CNOT(wires=[q, q + 1])
    return [qml.expval(qml.PauliZ(q)) for q in range(4)]
rng = np.random.RandomState(0); worst = 0
for _ in range(20):
    x = rng.uniform(-np.pi, np.pi, 4); w = rng.uniform(-np.pi, np.pi, (3, 4))
    a = np.array(ref(x, w)); b = circuit(torch.tensor(x[None], dtype=torch.float32), torch.tensor(w, dtype=torch.float32)).numpy()[0]; worst = max(worst, np.abs(a - b).max())
print('max |PennyLane - torch simulator| =', worst); assert worst < 1e-5
