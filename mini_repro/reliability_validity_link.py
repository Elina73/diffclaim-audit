"""Does the synthetic have a role REAL DATA CANNOT FILL? Yes: VALIDITY.
On real data the true chapter divergences are unknown -> we can only measure RELIABILITY (test-retest).
With planted ground truth we can measure BOTH reliability AND validity (recovered ranking vs planted truth),
and show they move together. That bridges 'reliability' (measurable on real data) to 'validity' (what we care about).
This is NOT the rigged confirmatory role (matching the real curve); it's parameter-robust & qualitative."""
import numpy as np, pandas as pd
from collections import defaultdict
rng=np.random.default_rng(0)
C=22; TPC=45; NT=C*TPC; k=2
def world(sig_chap, sig_topic=0.05):
    chap=0.6+rng.normal(0,sig_chap,C)
    topic=np.repeat(chap,TPC)+rng.normal(0,sig_topic,NT)
    return chap, topic, np.repeat(np.arange(C),TPC)
def sp(x,y): return float(np.corrcoef(pd.Series(x).rank(),pd.Series(y).rank())[0,1])
def run(chap_truth, topic, tchap, sigma_q, r, budget, nrep=20, minc=4):
    rels=[]; vals=[]
    for _ in range(nrep):
        subs=[rng.choice(NT,size=k,replace=False) for _ in range(budget)]
        obs=[topic[s].mean()+rng.normal(0,sigma_q/np.sqrt(r)) for s in subs]
        # reliability: split-half
        idx=rng.permutation(budget); half=budget//2
        def per_chap(ids):
            acc=defaultdict(list)
            for j in ids:
                for tp in subs[j]: acc[tchap[tp]].append(obs[j])
            return {c:np.mean(v) for c,v in acc.items() if len(v)>=minc}
        a=per_chap(idx[:half]); b=per_chap(idx[half:])
        common=sorted(set(a)&set(b))
        if len(common)>=5: rels.append(sp([a[c] for c in common],[b[c] for c in common]))
        # validity: pooled estimate vs planted truth
        full=per_chap(idx)
        cc=sorted(full)
        if len(cc)>=5: vals.append(sp([full[c] for c in cc],[chap_truth[c] for c in cc]))
    return (np.mean(rels) if rels else np.nan, np.mean(vals) if vals else np.nan)

print("=== RELIABILITY vs VALIDITY across conditions (planted ground truth) ===")
print(f"{'sig_chap':>8} {'sigma_q':>8} {'budget':>7} {'reliab':>8} {'validity':>9}")
pts=[]
for sig_chap in [0.03,0.06,0.12,0.25]:
    chap_truth, topic, tchap = world(sig_chap)
    for sigma_q in [0.08,0.25]:
        for budget in [120,300,800]:
            rel,val=run(chap_truth,topic,tchap,sigma_q,5,budget)
            pts.append((rel,val))
            print(f"{sig_chap:>8.2f} {sigma_q:>8.2f} {budget:>7} {rel:>8.2f} {val:>9.2f}")
R=np.array([p for p in pts if np.isfinite(p[0]) and np.isfinite(p[1])])
print(f"\nCorrelation(reliability, validity) across all {len(R)} conditions = {sp(R[:,0],R[:,1]):.3f}")
print(f"mean |validity - reliability| = {np.mean(np.abs(R[:,0]-R[:,1])):.3f}")
print("=> high split-half reliability => recovers the planted truth (validity); near-chance reliability => no validity.")
print("=> This is the bridge real data cannot provide (real chapter truth is unknown). PARAMETER-ROBUST, not a curve-match.")
