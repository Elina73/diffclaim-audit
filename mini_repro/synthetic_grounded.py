"""De-circularized positive control: ALL generative params measured from real data (no tuning).
Measured (flant5_large_flant5_xxl, deconvolved):
  per-question noise sigma_q = 0.2515
  true topic heterogeneity std (within chapter) = sqrt(0.124^2 - sigma_q^2/5) ~ 0.052
  true between-chapter signal std = sqrt(0.0266^2 - ...) ~ 0.023
Plug in -> predict chapter split-half vs budget -> compare to REAL curve (held-out validation).
Then vary signal/noise to make the honest 'recoverable in principle, but expensive' point."""
import numpy as np, pandas as pd
from collections import defaultdict
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT="."
rng=np.random.default_rng(0)

C=22                      # ICD chapters
TOPICS_PER_C=45           # ~993 topics / 22
NT=C*TOPICS_PER_C
BASE=0.6                  # typical Mean Distance level
k=2                       # subset size

def make_world(sig_chap, sig_topic):
    chap=BASE+rng.normal(0,sig_chap,C)
    topic=np.repeat(chap,TOPICS_PER_C)+rng.normal(0,sig_topic,NT)
    tchap=np.repeat(np.arange(C),TOPICS_PER_C)
    return topic,tchap

def splithalf(topic,tchap, sigma_q, r, budget, nrep=30, minc=4):
    cors=[]
    for _ in range(nrep):
        subs=[rng.choice(NT,size=k,replace=False) for _ in range(budget)]
        # each subset: Mean Distance = mean over k topics' latent, observed with noise sigma_q/sqrt(r)
        obs=[topic[s].mean()+rng.normal(0,sigma_q/np.sqrt(r)) for s in subs]
        idx=rng.permutation(budget); half=budget//2
        def per_chap(ids):
            acc=defaultdict(list)
            for j in ids:
                for tp in subs[j]: acc[tchap[tp]].append(obs[j])
            return {c:np.mean(v) for c,v in acc.items() if len(v)>=minc}
        a=per_chap(idx[:half]); b=per_chap(idx[half:])
        common=sorted(set(a)&set(b))
        if len(common)<5: continue
        x=pd.Series([a[c] for c in common]).rank(); y=pd.Series([b[c] for c in common]).rank()
        cors.append(np.corrcoef(x,y)[0,1])
    return np.mean(cors) if cors else np.nan

budgets=[60,120,240,480,800]
# MEASURED params (flant5)
SIG_CHAP, SIG_TOPIC, SIGMA_Q = 0.023, 0.052, 0.2515
topic,tchap=make_world(SIG_CHAP,SIG_TOPIC)

print("=== Grounded synthetic (MEASURED params, no tuning) vs REAL flant5 curve ===")
print("real flant5 chapter split-half (from budget_reliability_law, r=5): ~0.45 at budget 800")
print(f"\n{'budget':>7} {'synth r=5':>10} {'synth r=2':>10} {'synth r=20':>11}")
for b in budgets:
    r5=splithalf(topic,tchap,SIGMA_Q,5,b)
    r2=splithalf(topic,tchap,SIGMA_Q,2,b)
    r20=splithalf(topic,tchap,SIGMA_Q,20,b)
    print(f"{b:>7} {r5:>10.2f} {r2:>10.2f} {r20:>11.2f}")

# Honest message: vary planted chapter signal to show it's a SIGNAL problem too, not only noise
print("\n=== Sensitivity: chapter split-half at budget=800, r=5, vs planted chapter-signal strength ===")
print(f"{'sig_chap':>9} {'reliab':>8}   (measured real sig_chap ~ 0.023)")
for sc in [0.02,0.05,0.1,0.2,0.4]:
    tp,tc=make_world(sc,SIG_TOPIC)
    print(f"{sc:>9.3f} {splithalf(tp,tc,SIGMA_Q,5,800):>8.2f}")

# figure: grounded synthetic curves at measured params, several r
plt.figure(figsize=(5.2,3.8))
for r,mk in [(2,'^:'),(5,'o-'),(20,'s--'),(100,'d-.')]:
    ys=[splithalf(topic,tchap,SIGMA_Q,r,b) for b in budgets]
    plt.plot(budgets,ys,mk,lw=1.5,label=f'r={r} questions/topic')
plt.axhline(0.7,color='gray',ls=':',lw=1); plt.text(budgets[0],0.71,'usable 0.7',fontsize=7,color='gray')
plt.xlabel('query budget (subset evaluations)'); plt.ylabel('chapter split-half reliability')
plt.title('Grounded positive control (params measured from real data):\nlocalization recoverable, but only at large budget AND many questions/topic',fontsize=8.5)
plt.legend(fontsize=7); plt.grid(alpha=0.3); plt.ylim(-0.1,1.05); plt.tight_layout()
plt.savefig(f"{OUT}/synthetic_grounded.png",dpi=140)
print("\nsaved synthetic_grounded.png")
