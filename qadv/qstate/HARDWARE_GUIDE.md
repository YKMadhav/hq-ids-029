# Running the quantum-state experiment on IBM hardware — every step

**Read this first (honest expectation).** The exact analysis (`results/qadv/FINDINGS.md`) says that for N = 2-4 copies the best possible quantum measurement beats the best classical one by only 0.0001-0.0013 in error, far below the 0.005 bar fixed in advance, and the trained shallow circuits are *worse* than "measure every copy in X". A noisy device will not change that. So this hardware run is a **pipeline/noise demonstration, not a test that can show advantage**. With the default size the 95% CI on each error is about ±0.012, so a 0.006 difference cannot be resolved on the free allowance. Run it only if you want to see the whole thing work on a real device.

Official docs I used: [Save your login credentials](https://quantum.cloud.ibm.com/docs/en/guides/save-credentials), [Plans overview](https://quantum.cloud.ibm.com/docs/guides/plans-overview).

## 1. IBM account and plan
1. Go to https://quantum.cloud.ibm.com and create/log in with an IBMid.
2. Choose the **Open Plan** (free). Per the plans page it gives the equivalent of up to **10 minutes per 28-day rolling window**, and Open Plan instances can only be created in the **us-east** region. Check the current allowance on the dashboard; it changes.

## 2. API key and instance
1. On the dashboard, create an **API key** and copy it somewhere private. Never paste it into a chat, a file in a git repo, or a screenshot.
2. Optional but safest: open the **Instances** page, hover the instance CRN, click the copy icon, and keep it.

## 3. Python environment (Python 3.10 or newer)
```
python -m venv qenv
# Linux/macOS:  source qenv/bin/activate
# Windows PowerShell:  qenv\Scripts\Activate.ps1
pip install qiskit qiskit-aer qiskit-ibm-runtime numpy
```

## 4. Get the code
```
git clone https://github.com/YKMadhav/hq-ids-029.git
cd hq-ids-029
git checkout claude/forensic-additions
cd qadv/qstate
```
Only `hw_run.py` and `trained_params.json` are needed (no other repo files, no data, no PyTorch).

## 5. Save your credentials (once)
```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(token="<API_KEY>", instance="<CRN_or_instance_name>", name="open", set_as_default=True)
```
This writes `~/.qiskit/qiskit-ibm.json`. If you skip `instance`, the library tries your default instance. Delete the line with your key from any shell history you share.

## 6. Local dry runs (cost nothing; do these first)
```
python hw_run.py --mode ideal --key N2_L2 --circuits 1500 --shots 10
python hw_run.py --mode fake  --key N2_L2 --circuits 2000 --shots 10
```
Expected (my runs): ideal VQC error about 0.43 and classical about 0.42-0.43; fake noisy backend: VQC ~0.434, classical ~0.429. Each takes seconds. If these fail, fix them before touching hardware.

## 7. Tiny real run to measure your quota use
```
python hw_run.py --mode ibm --key N2_L2 --circuits 50 --shots 4
```
It picks the least busy real device (or add `--backend ibm_xxxxx`; list names on the dashboard). It prints the job id and the transpiled depth. Wait for the queue (minutes to hours). Then open the dashboard's **Jobs** page and note the **quantum seconds** the job used.

## 8. Full real run
Scale up only if the tiny run used a small fraction of your allowance:
```
python hw_run.py --mode ibm --key N2_L2 --circuits 2000 --shots 10 --out qstate_result_ibm_N2_L2.json
```
This submits 4 jobs (two circuits x two classes, 20,000 shots each). Optional second configuration: `--key N3_L4` (3 qubits, deeper, noisier).

## 9. What to send back
Attach `qstate_result_ibm_N2_L2.json` (and `..._N3_L4.json` if run) to the chat. They contain backend name, errors with 95% CIs, and the ideal values for comparison. Do not send your API key.

## 10. How to read the result
- Hardware error for `vqc` vs `classical`: expect both near 0.43-0.45, with `classical` not worse than `vqc`. Overlapping CIs = no resolvable difference.
- `vqc` below `classical` with non-overlapping CIs would be a genuine surprise worth repeating (different day, different backend, larger K).
- Both above the ideal values = device noise; that is normal.

## 11. Troubleshooting
- `InvalidAccountError` / 401: re-save credentials; check the API key and that `instance` matches the Open Plan instance.
- No backends / `least_busy` error: pass `--backend <name>` from your dashboard's list.
- Job stuck `Queued`: normal on free plans; leave the script running or re-run `QiskitRuntimeService().job("<job_id>").result()` later.
- Quota exceeded: wait for the rolling 28-day window; reduce `--circuits`.
- The `fake` mode needs `qiskit-ibm-runtime`'s `fake_provider` (included in recent versions).
