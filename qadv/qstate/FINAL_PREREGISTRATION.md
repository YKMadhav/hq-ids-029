# Final checks (written before running)
Open items: (1) does the adaptive classical gap close in the continuum of measurement axes? (2) do other settings from the sweep survive a strong (adaptive, 32-axis) classical side? (3) does anything change at larger N for S*?
Procedure, all exact:
 (1) S* (rotate f in [0.7,1.0], delta<=0.30, p<=0.02): adaptive classical error with 8, 16, 32, 64 axes (N=2, 3; N=4 as far as time allows); extrapolate gap vs 1/axes^2 to the continuum (linear fit on the finest three points).
 (2) The six sweep settings with the largest N=4 fixed-strategy gap other than S*: adaptive 32 axes, N=2,3,4.
 (3) S* at N=5 and 6: adaptive with 16 axes (an UPPER bound on the classical error; so the gap reported is an upper bound on the true gap).
Decision: the pre-registered claim "quantum advantage on quantum-state input" is supported only if the extrapolated continuum adaptive gap at S* is >= 0.005 at >= 2 of N=2,3,4, OR any setting in (2) keeps an adaptive 32-axis gap >= 0.005 at >= 2 of N=2,3,4 AND a trained VQC (L<=4) beats the 32-axis adaptive classical by >= 0.005 there. Otherwise: no quantum advantage found, and this line of work is closed.
