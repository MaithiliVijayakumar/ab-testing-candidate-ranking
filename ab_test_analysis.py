"""
A/B Test Analysis: Candidate Ranking Experiment (synthetic data)
Scenario: a talent marketplace tests a new ranking algorithm (variant) against the
current one (control). Primary metric: interview-booking rate (binary).
Secondary metric: time to first response in hours (continuous).
Guardrail metric: candidate complaint rate (binary).
All data is synthetic and generated with a fixed random seed.
"""
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
ALPHA, POWER = 0.05, 0.80

# 1. Design: sample size from power analysis
BASE, MDE = 0.10, 0.012          # baseline 10%, minimum detectable effect +1.2pp
es = proportion_effectsize(BASE + MDE, BASE)
n_req = int(np.ceil(NormalIndPower().solve_power(es, power=POWER, alpha=ALPHA, ratio=1)))
print(f"Required sample size per group (alpha=0.05, power=0.80, MDE=+1.2pp): {n_req}")

# 2. Simulate experiment (n slightly above requirement)
N = 12000
TRUE = {"control": (0.100, 6.0, 0.030), "variant": (0.1125, 5.7, 0.031)}
frames = []
for g, (p, mu, c) in TRUE.items():
    frames.append(pd.DataFrame({
        "group": g,
        "device": rng.choice(["mobile", "desktop"], N, p=[0.6, 0.4]),
        "booked": rng.binomial(1, p, N),
        "resp_hours": rng.lognormal(np.log(mu), 0.6, N),
        "complaint": rng.binomial(1, c, N)}))
df = pd.concat(frames, ignore_index=True)

c, v = df[df.group == "control"], df[df.group == "variant"]

# 3. Sample Ratio Mismatch check
chi_srm = stats.chisquare([len(c), len(v)])
print(f"SRM check: control={len(c)}, variant={len(v)}, p={chi_srm.pvalue:.3f} (no mismatch if p>0.01)")

# 4. Primary metric: two-proportion z-test + CI
x = np.array([v.booked.sum(), c.booked.sum()]); n = np.array([len(v), len(c)])
z, p_prim = proportions_ztest(x, n)
p_v, p_c = x / n
diff = p_v - p_c
se = np.sqrt(p_v*(1-p_v)/n[0] + p_c*(1-p_c)/n[1])
ci = (diff - 1.96*se, diff + 1.96*se)
print(f"\nPRIMARY booking rate: control={p_c:.4f}, variant={p_v:.4f}")
print(f"  abs lift={diff*100:.2f}pp, relative lift={diff/p_c*100:.1f}%")
print(f"  z={z:.3f}, p={p_prim:.4f}, 95% CI for diff=({ci[0]*100:.2f}pp, {ci[1]*100:.2f}pp)")
cohen_h = proportion_effectsize(p_v, p_c)
print(f"  Cohen's h={cohen_h:.3f}")

# 5. Secondary metric: Welch t-test on log response time + bootstrap CI on mean diff
t_stat, p_sec = stats.ttest_ind(np.log(v.resp_hours), np.log(c.resp_hours), equal_var=False)
boot = [rng.choice(v.resp_hours, len(v)).mean() - rng.choice(c.resp_hours, len(c)).mean() for _ in range(2000)]
bci = np.percentile(boot, [2.5, 97.5])
print(f"\nSECONDARY response time (hrs): control={c.resp_hours.mean():.2f}, variant={v.resp_hours.mean():.2f}")
print(f"  Welch t (log scale) p={p_sec:.4f}, bootstrap 95% CI for mean diff=({bci[0]:.2f}, {bci[1]:.2f}) hrs")

# 6. Guardrail: complaint rate
xg = np.array([v.complaint.sum(), c.complaint.sum()])
_, p_guard = proportions_ztest(xg, n)
print(f"\nGUARDRAIL complaint rate: control={xg[1]/n[1]:.4f}, variant={xg[0]/n[0]:.4f}, p={p_guard:.4f}")

# 7. Multiple testing correction (Holm) across the 3 metrics
rej, p_adj, _, _ = multipletests([p_prim, p_sec, p_guard], alpha=ALPHA, method="holm")
print("\nHolm-adjusted p-values (primary, secondary, guardrail):", np.round(p_adj, 4), "reject:", rej)

# 8. Segment analysis (device)
print("\nSEGMENTS (booking rate lift by device):")
for d, g in df.groupby("device"):
    a, b = g[g.group == "variant"].booked, g[g.group == "control"].booked
    _, pp = proportions_ztest([a.sum(), b.sum()], [len(a), len(b)])
    print(f"  {d}: control={b.mean():.4f}, variant={a.mean():.4f}, lift={(a.mean()-b.mean())*100:.2f}pp, p={pp:.4f}")

# 9. Post-hoc power
ach_power = NormalIndPower().solve_power(cohen_h, nobs1=N, alpha=ALPHA, ratio=1)
print(f"\nAchieved power at observed effect: {ach_power:.2f}")

# 10. Chart
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
lo = [proportion_confint(x[1], n[1])[0], proportion_confint(x[0], n[0])[0]]
hi = [proportion_confint(x[1], n[1])[1], proportion_confint(x[0], n[0])[1]]
rates = [p_c, p_v]
ax[0].bar(["Control", "Variant"], rates, yerr=[np.array(rates)-lo, np.array(hi)-np.array(rates)], capsize=6, color=["#999", "#2a6fdb"])
ax[0].set_title("Interview-booking rate (95% CI)"); ax[0].set_ylabel("Rate")
ax[1].hist(boot, bins=40, color="#2a6fdb"); ax[1].axvline(0, color="k", ls="--")
ax[1].set_title("Bootstrap: response-time mean diff (hrs)")
plt.tight_layout(); plt.savefig("ab_test_results.png", dpi=150)
print("\nSaved ab_test_results.png")
