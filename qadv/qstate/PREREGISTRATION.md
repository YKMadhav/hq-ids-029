# Pre-registration: quantum-state link monitoring, copy complexity (written before computing anything)

Question: given N copies of the qubit that arrives over a link, can a model that processes the copies COLLECTIVELY (quantum) decide "clean vs attacked" with lower error than the best strategy that measures each copy separately (classical measure-then-decide)?

Setup. Sender transmits |+> (Bloch vector (1,0,0)). Link instance parameters are unknown and drawn from fixed priors:
- Clean: misalignment angle delta ~ U(0, 0.30) rad (rotation about Y), depolarising strength p ~ U(0, 0.15).
- Attacked: same delta and p, PLUS partial intercept-resend dephasing fraction f ~ U(0.05, 0.30) (Bloch x,y components multiplied by (1 - f)).
Bloch vector of the received qubit: clean (1-p)(cos delta, 0, sin delta); attacked: ((1-f)(1-p) cos delta, 0, (1-p) sin delta). Classes equiprobable. The decision uses N copies of ONE instance (same delta, p, f for all copies).

Two quantities, both computed exactly by quadrature on the prior (no sampling noise):
- H(N): Helstrom error of the class-averaged N-copy states, 0.5 (1 - 0.5 || rho0bar - rho1bar ||_1). This is the best error over ALL quantum measurements, collective included.
- C(N): best Bayes error over NON-ADAPTIVE single-copy projective strategies: each copy measured along an axis in the x-z plane (8 axes at multiples of pi/8), any allocation of the N copies over the axes, Bayes-optimal decision on the outcome counts. Upper bound on any learned classifier using such measurements. Adaptive strategies and Pauli-Y axes are not covered (Y carries no information in this prior).
Realisable quantum model: hardware-efficient variational unitary (RY, RZ per qubit + CNOT ladder, L layers) on N qubits, one measured qubit, one-shot decision, trained to minimise exact error on the class-averaged states (10 restarts), L in {1,2,3,4} reported all.

Decision rule (fixed now):
- "Quantum advantage exists in principle" at N if H(N) < C(N) by at least 0.005 absolute (and the gap exceeds the quadrature-convergence change when the grid is doubled).
- "Realisable with a shallow circuit" if the trained VQC error at some L<=4 is below C(N) by at least 0.005.
- Overall claim ("quantum helps on quantum-state input") requires both at N=2,3 and 4 -> at least two of the three N values. Anything else is reported as no demonstrated advantage; a Helstrom gap without a realisable circuit is reported as such.
Hardware (IBM) is only attempted for an N where both criteria hold. Hardware noise is expected to erase small gaps; the hardware test compares measured error with C(N) AND with the noisy-simulator prediction.
The priors above are my design choices (circularity risk); a sensitivity sweep over prior widths is reported but is post hoc.
