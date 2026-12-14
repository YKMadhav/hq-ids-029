#!/usr/bin/env python3
"""Print (and save to reproduction/logs/env.json) the interpreter, platform and key package versions of this run."""
import importlib.metadata as m, json, os, platform, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pk = {}
for n in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'xgboost', 'torch', 'pennylane', 'qiskit', 'qiskit-aer', 'qiskit-ibm-runtime', 'matplotlib', 'pytest']:
    try: pk[n] = m.version(n)
    except m.PackageNotFoundError: pk[n] = None
rep = dict(python=platform.python_version(), platform=platform.platform(), machine=platform.machine(), cpu_count=os.cpu_count(), packages=pk)
os.makedirs(os.path.join(REPO, 'reproduction', 'logs'), exist_ok=True)
json.dump(rep, open(os.path.join(REPO, 'reproduction', 'logs', 'env.json'), 'w'), indent=1)
print(json.dumps(rep, indent=1))
