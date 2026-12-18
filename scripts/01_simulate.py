"""Simulation: estimating which patient subgroups benefit in a two-arm randomized trial.
Compares (1) one pooled effect, (2) independent subgroup analyses, (3) a Bayesian hierarchical model."""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from hierarchical import posterior_subgroups
rng = np.random.default_rng(2021)
K, n_per_arm, sigma, reps = 6, 40, 1.0, 400      # 6 subgroups, 40 patients per arm per subgroup, outcome SD 1
scenarios = {
    "No effect anywhere":        np.zeros(K),
    "Same effect everywhere":    np.full(K, 0.30),
    "Graded effects":            np.linspace(-0.1, 0.5, K),
    "One subgroup benefits":     np.array([0, 0, 0, 0, 0, 0.6]),
}
rows = []
for name, theta in scenarios.items():
    err = {"Pooled": [], "Independent": [], "Hierarchical": []}
    cov = {"Independent": [], "Hierarchical": []}
    claim = {"Independent": [], "Hierarchical": []}        # claimed benefit per subgroup
    for _ in range(reps):
        yt = rng.normal(theta[:, None], sigma, (K, n_per_arm)).mean(1)
        yc = rng.normal(0, sigma, (K, n_per_arm)).mean(1)
        y = yt - yc; s = np.full(K, sigma * np.sqrt(2 / n_per_arm))
        pooled = y.mean()
        th, _, _ = posterior_subgroups(y, s, tau_scale=0.3, rng=rng)
        hm = th.mean(0); lo, hi = np.percentile(th, [5, 95], 0)
        err["Pooled"].append((pooled - theta) ** 2); err["Independent"].append((y - theta) ** 2); err["Hierarchical"].append((hm - theta) ** 2)
        cov["Independent"].append((theta >= y - 1.645 * s) & (theta <= y + 1.645 * s)); cov["Hierarchical"].append((theta >= lo) & (theta <= hi))
        claim["Independent"].append(y - 1.645 * s > 0)              # one-sided 5% test per subgroup
        claim["Hierarchical"].append((th > 0).mean(0) > 0.95)        # posterior P(benefit) > 0.95
    truly = theta > 0
    for m in ["Pooled", "Independent", "Hierarchical"]:
        r = dict(scenario=name, method=m, rmse=float(np.sqrt(np.mean(err[m]))))
        if m != "Pooled":
            c = np.array(claim[m])
            r["coverage90"] = float(np.mean(cov[m]))
            r["power"] = float(c[:, truly].mean()) if truly.any() else float("nan")
            r["false_claims"] = float(c[:, ~truly].mean()) if (~truly).any() else float("nan")
            r["any_false_claim"] = float(c[:, ~truly].any(1).mean()) if (~truly).any() else float("nan")
        rows.append(r)
lines = [f"K={K} subgroups, {n_per_arm} patients/arm/subgroup, {reps} simulated trials per scenario",
         f"{'scenario':24s} {'method':13s} {'RMSE':>6s} {'cover90':>8s} {'power':>6s} {'false+':>7s} {'any false+':>10s}"]
f = lambda x: "  -  " if x is None or x != x else f"{x:.2f}"
for r in rows:
    lines.append(f"{r['scenario']:24s} {r['method']:13s} {r['rmse']:6.3f} {f(r.get('coverage90')):>8s} {f(r.get('power')):>6s} {f(r.get('false_claims')):>7s} {f(r.get('any_false_claim')):>10s}")
out = "\n".join(lines); print(out); (root / "results/simulation_results.txt").write_text(out + "\n")

# Figure: one example trial in the "One subgroup benefits" scenario
theta = scenarios["Graded effects"]
yt = rng.normal(theta[:, None], sigma, (K, n_per_arm)).mean(1); yc = rng.normal(0, sigma, (K, n_per_arm)).mean(1)
y = yt - yc; s = np.full(K, sigma * np.sqrt(2 / n_per_arm)); th, _, _ = posterior_subgroups(y, s, tau_scale=0.3, rng=rng)
x = np.arange(K)
plt.errorbar(x - 0.12, y, yerr=1.645 * s, fmt="o", label="Independent (90% CI)", color="#999")
hm = th.mean(0); lo, hi = np.percentile(th, [5, 95], 0)
plt.errorbar(x + 0.12, hm, yerr=[hm - lo, hi - hm], fmt="s", label="Hierarchical (90% CrI)", color="#2f5d8a")
plt.scatter(x, theta, marker="x", color="crimson", zorder=5, label="True effect")
plt.axhline(0, color="k", lw=0.8); plt.xticks(x, [f"Subgroup {i+1}" for i in x], fontsize=8)
plt.ylabel("Treatment effect (SD units)"); plt.title("Example trial, graded effects: shrinkage toward the overall effect"); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(root / "figures/example_trial.png", dpi=150)
