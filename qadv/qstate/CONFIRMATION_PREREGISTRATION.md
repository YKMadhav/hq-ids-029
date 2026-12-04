# Pre-registration (confirmation of a post hoc sweep finding) — written before running the checks below

Finding to confirm: in the post hoc sweep (`sweep.py`, 576 settings), the exact quantum (Helstrom) vs best fixed single-copy gap is large only for the 'rotate' attack with large angles in nearly clean links (gap 0.019 at N=2, 0.037 at N=4). The sweep searched 576 settings, so this is a selected maximum: it is an EXISTENCE result about one prior family, not evidence about real attacks.

Setting S* (chosen now, from the sweep table; the one with the original misalignment range and the largest N=2 gap): attack 'rotate' (adds rotation f about Y, f ~ U(0.7, 1.0) rad), clean misalignment delta ~ U(0, 0.30), depolarising p ~ U(0, 0.02).

Checks, N = 2, 3, 4 (all exact, no sampling):
 (a) ADAPTIVE classical: exact adaptive Bayes error (adaptive.py dynamic programme, 8 axes) minus Helstrom >= 0.005 at >= 2 of 3 N -> advantage survives adaptivity.
 (b) FINER AXES: repeat the non-adaptive bound with 24 in-plane axes; the gap must remain >= 0.005 at >= 2 of 3 N.
 (c) REALISABLE: a trained hardware-efficient VQC (L <= 4, same architecture/training as bounds.py) must have exact error below the best classical bound from (a)/(b) by >= 0.005 at >= 2 of 3 N.
Verdict: "quantum advantage on quantum-state input in family S*" only if (a), (b) and (c) all hold. If (a)/(b) hold but (c) fails: advantage in principle, not realised by shallow circuits. If (a) or (b) fails: the sweep gap was a restriction artifact.
Only if the full verdict holds is a hardware run meaningful; hardware noise is expected to erase part of the gap (reported against noisy simulation first).
