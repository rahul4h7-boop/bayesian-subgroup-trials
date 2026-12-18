"""Bayesian hierarchical (normal-normal) model for subgroup treatment effects.

Each subgroup k has an estimated effect y_k with known standard error s_k:
    y_k ~ N(theta_k, s_k^2),  theta_k ~ N(mu, tau^2),  mu ~ flat,  tau ~ Half-Normal(tau_scale).
tau is integrated over a grid, so the posterior is exact up to the grid (no MCMC needed).
"""
import numpy as np

def posterior_subgroups(y, s, tau_scale=0.5, grid=400, draws=4000, rng=None):
    rng = rng or np.random.default_rng()
    y, s = np.asarray(y, float), np.asarray(s, float)
    taus = np.linspace(1e-4, 4 * tau_scale, grid)
    logp = np.empty(grid)
    for i, t in enumerate(taus):
        v = s**2 + t**2; w = 1 / v
        mu_hat = np.sum(w * y) / np.sum(w); v_mu = 1 / np.sum(w)
        logp[i] = (-0.5 * np.sum(np.log(v)) - 0.5 * np.sum((y - mu_hat) ** 2 / v)
                   + 0.5 * np.log(v_mu) - 0.5 * (t / tau_scale) ** 2)
    p = np.exp(logp - logp.max()); p /= p.sum()
    t = rng.choice(taus, size=draws, p=p)
    v = s[None, :] ** 2 + t[:, None] ** 2; w = 1 / v
    v_mu = 1 / w.sum(1); mu = rng.normal((w * y).sum(1) * v_mu, np.sqrt(v_mu))
    prec = 1 / s**2 + 1 / t[:, None] ** 2
    mean = (y / s**2 + mu[:, None] / t[:, None] ** 2) / prec
    theta = rng.normal(mean, np.sqrt(1 / prec))
    return theta, mu, t
