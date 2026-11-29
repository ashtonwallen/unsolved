"""darkrule.py FID TAG [q ...]: thresholds from the injection distributions (v, br, tex at quantile q; ann>=0.92;
area<=30 m2), recovery of injected S6 copies, and scan spots passing (per km2 of usable padded ellipse)."""
import sys, numpy as np
import os; DV=float(os.environ.get("DV","0")); fid,tag=sys.argv[1],sys.argv[2]; qs=[float(q) for q in sys.argv[3:]] or [0.8,0.9,0.95]
z=np.load(f'../out/soft/dark_{fid}_{tag}.npz'); j=np.load(f'../out/soft/darkinj_{fid}.npz'); ok=np.isfinite(j['v'])
def passes(s,t): return (s['v']<=t[0])&(s['br']<=t[1])&(s['tex']<=t[2])&(s['ann']>=0.92)&(s['area']<=30)
print(f"{fid}: injections usable {ok.mean():.2f}; scan spots {len(z['v'])}; usable padded {float(z['ap']):.1f} km2, 3-sigma {float(z['a3']):.1f} km2")
for q in qs:
    t=[np.nanquantile(j["v"],q)+DV,np.nanquantile(j['br'],q),np.nanquantile(j['tex'],q)]
    rec=(passes(j,t)&ok).sum()/len(ok); p=passes(z,t); n=p.sum()
    print(f'  q {q:.2f}: v<={t[0]:.3f} br<={t[1]:.3f} tex<={t[2]:.3f} -> recovery {rec:.2f}, spots {n} ({n/float(z["ap"]):.2f}/km2), in 3-sigma {(p&z["in3"]).sum()}')
