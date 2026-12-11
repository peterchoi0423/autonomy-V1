import os  # noqa: E402
_A = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # final/analysis
import pickle, sys, numpy as np
for f in sys.argv[1:]:
    A = pickle.load(open(f, 'rb'))['align']
    ok = [r for r in A if r['ok']]
    dJ = np.array([r['fit_J'] - r['J_or'] for r in ok]); dp = np.array([r['prog_fit'] - r['prog_or'] for r in ok])
    keys = list(ok[0]['terms_fit'])
    D = np.array([[r['terms_fit'][k] - r['terms_or'][k] for k in keys] for r in ok])
    pos = np.clip(D, 0, None).sum(0)
    ff = [r for r in ok if r.get('ff_err') is not None and np.isfinite(r['ff_err']) and r['ff_err'] <= 0.08]
    print(f"{f}: states {len(A)}, with feasible {len(ok)}; OCP J higher {np.mean(dJ>0)*100:.0f}% (median dJ {np.median(dJ):+.2f}); OCP farther {np.mean(dp>0)*100:.0f}% (median {np.median(dp):+.2f} m)")
    print('   share of J increase:', {k: f"{pos[i]/pos.sum()*100:.0f}%" for i, k in enumerate(keys)}, ' median diff:', {k: round(float(np.median(D[:, i])), 2) for i, k in enumerate(keys)})
    if ff:
        dJf = np.array([r['J_ff'] - r['J_or'] for r in ff])
        Df = np.array([[r['terms_ff'][k] - r['terms_or'][k] for k in keys] for r in ff]); pf = np.clip(Df, 0, None).sum(0)
        print(f"   feasible OCP-like (err<=8cm) states {len(ff)}: J higher {np.mean(dJf>0)*100:.0f}%, slip share {pf[keys.index('slip')]/pf.sum()*100:.0f}%")
