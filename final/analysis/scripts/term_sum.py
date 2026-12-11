"""L112 (report 3.2): per-term cost of the best right-passing minus the best left-passing sample at every cycle where
both sides had feasible samples, t 2.6-3.5 s (shadow run with SH_TERMS). Prints the medians quoted in the report."""
import os  # noqa: E402
_A = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # final/analysis
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'lossdec_shadow_L112_wac_terms.pkl')
S = pickle.load(open(f, 'rb'))['shadow']
both = [r for r in S if 2.6 <= r['t'] <= 3.5 and r['side_terms']['L'].get('n_feas', 0) > 0 and r['side_terms']['R'].get('n_feas', 0) > 0]
keys = list(both[0]['side_terms']['R']['terms'])
D = np.array([[r['side_terms']['R']['terms'][k] - r['side_terms']['L']['terms'][k] for k in keys] for r in both])
dJ = np.array([r['side_terms']['R']['J'] - r['side_terms']['L']['J'] for r in both])
print(f'cycles with feasible samples on both sides: {len(both)} (t {both[0]["t"]:.2f}-{both[-1]["t"]:.2f} s)')
print('median right - left, best sample per side:', {k: round(float(np.median(D[:, i])), 2) for i, k in enumerate(keys)},
      f'| J {np.median(dJ):+.2f}')
