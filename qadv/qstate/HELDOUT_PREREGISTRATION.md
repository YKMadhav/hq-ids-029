# Held-out confirmation (written before running; the setting below is NOT in the 576-setting sweep grid)

Why: the sweep/final checks found that for the 'rotate' attack with noisier links (p up to 0.08-0.15) the exact gap between Helstrom and the best ADAPTIVE 32-axis classical strategy stays 0.0075-0.0125 (N=3) and 0.013-0.020 (N=4), and shallow circuits (L<=4) capture part of it at N=3 (win of 0.0045-0.0075) but not at N=4. These settings were selected from a search, so a fresh setting is needed.

Held-out setting H*: attack 'rotate', f ~ U(0.5, 0.9) rad, clean misalignment delta ~ U(0, 0.20), depolarising p ~ U(0, 0.12). (f range, delta range and p range all differ from every grid value.)
Quantities (exact, quadrature on 24x8x16 nodes): Helstrom H(N); adaptive classical A32(N) (8 in-plane axes refined to 32; an upper bound on the best classical error); trained VQC error V(N) = best over L in {2,4,6,8}, 10 restarts, 600 Adam steps (same architecture as bounds.py), N = 2, 3, 4.
Success = "quantum advantage found on quantum-state input (in family H*)": A32(N) - V(N) >= 0.005 at BOTH N=3 and N=4. Weaker outcome "advantage in principle": A32(N) - H(N) >= 0.005 at both N=3 and N=4 but the circuit criterion fails. Else: no advantage.
Caveats fixed in advance: A32 is an upper bound on the best classical error, so a win over A32 is slightly overstated (at S* going 32 -> 64 axes changed the adaptive error by about 0.0001-0.0003); noiseless exact computation, not hardware; one prior family of my design.
