# Run the trained hybrid's quantum layer on IBM hardware (free Open Plan)

**What this tests.** One already-trained 4-qubit hybrid (family DDoS held out, target NF3_TON, 890 parameters, seed 0). Its encoder and output layer run on your computer. Only the 4-qubit circuit runs on IBM, for 400 flows (200 attack, 200 benign) that were never trained on. You compare the hardware AUC with the exact-simulator AUC (0.9165). It does not test for quantum advantage, and it does not train anything on hardware.

**Expected cost: 0 money.** Open Plan = free, up to 10 minutes of QPU time per 28 days. The scripts stop at 420 s by default. Nothing is billed unless you create or pick a paid instance. You never need a paid plan for this.

## Files
- `hw_inputs.npz` the 400 flows' circuit angles, the trained weights, the output layer, and the exact simulator results (about 34 KB; contains no raw network data)
- `hwcommon.py`, `run_ibm.py`, `analyze.py`, `requirements.txt`
- `results/` simulator runs I already made for you (`ideal_200pc.json`, `noisy_200pc.json`)

## Step 0: IBM account (do this once)
1. Sign in at https://quantum.cloud.ibm.com with your free account. **If any page asks for a credit card or a payment method, stop and do not enter it.**
2. Create (or find) an instance on the **Open Plan** (region us-east). Note its name. The dashboard should show "Open Plan".
3. Create an API key. Keep it private. Do not paste it into chat or into any file in this folder.
4. Never click "Upgrade", and never create a Pay-As-You-Go, Flex or Premium instance.

## Step 1: set up Python (Mac, in this folder)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export IBM_QUANTUM_TOKEN='paste-your-key-here'   # only lives in this terminal window
```

## Step 2: free local checks (no IBM account used)
```bash
python3 run_ibm.py --mode ideal
python3 run_ibm.py --mode noisy
python3 analyze.py results/ideal_200pc.json results/noisy_200pc.json
```
You should see AUC close to 0.9165 in both (I got 0.9168 and 0.9186). If not, stop and send me the output.

## Step 3: tiny hardware test (10 circuits) and read the usage
```bash
python3 run_ibm.py --mode hardware --per-class 5 --instance YOUR_OPEN_PLAN_INSTANCE_NAME
```
- It prints the instance and plan. **If the plan is not "open", it stops by itself.** If it says it could not confirm the plan, check the dashboard says Open Plan before typing YES.
- Type `YES` when asked. It prints the QPU seconds used by that job. Also look at the usage on the IBM dashboard.
- Multiply: (seconds for 10 circuits) x 40 = the full run. If that is more than about 400 s, do not run the full run. Send me the number.

## Step 4: full run (400 circuits in chunks of 100)
```bash
python3 run_ibm.py --mode hardware --per-class 200 --instance YOUR_OPEN_PLAN_INSTANCE_NAME
python3 analyze.py results/ideal_200pc.json results/noisy_200pc.json results/hardware_200pc.json
```
It stops launching jobs once 420 s have been used (`--budget-seconds`), and any one job is capped at 200 s by IBM. The flows are interleaved, so a partial run is still class-balanced. Queue waiting time is free; only run time counts.

## Step 5: send me
`results/hardware_200pc.json`, `results/hardware_5pc.json` and the printed output of `analyze.py`. No key, no data.

## If something goes wrong
- `plan is not open` or no Open Plan instance: stop, do not create another instance, tell me.
- Error about `channel` or `instance`: package versions may differ from what I tested (qiskit-ibm-runtime 0.52, qiskit 2.x). Send me the error text.
- Job is queued for hours: it costs nothing while queued. You can cancel it from the dashboard.
- The first `--mode hardware` run never needs the 180-minute offer. Do not opt in.

## What I tested and what I could not
- Tested in my sandbox: the circuit matches the trained model (max difference 2.6e-7), the ideal and noisy-simulator runs, and the hardware code path with a stand-in that mimics IBM's service (chunking, budget stop, usage parsing, plan check).
- Not tested: the real IBM service. My sandbox cannot reach it. The `QiskitRuntimeService` options and `job.usage()` are written from the current documentation and could need a small fix on your side.
