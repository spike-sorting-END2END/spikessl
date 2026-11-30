"""
X1 of docs/workshop-arxiv-mechanism/arxiv_v2_content_plan.md: the synthetic layer of the mechanism theory (T1-T4).
Unconstrained-features model: every "spike" i of unit y_i has a free embedding E_i in R^d (no encoder), initialised
as a well-separated mixture E_i = mu_{y_i} + sigma0 xi (the structure an encoder could reach), then optimised under
one objective. Positive pairs come from an augmentation graph: the partner of i is a random other spike of the
same unit with probability omega (overlapping augmentations), otherwise i itself (its own view).
Batches: B = 256 spikes drawn with probability pi_k per unit (random), or P units x 256/P spikes (PK).

  T1 infonce   tau x batch units P x omega; measured share of the repulsion on same-unit negatives vs the
               closed form S = q e^{s_in/tau} / (q e^{s_in/tau} + (1-q) e^{s_out/tau}), q = same-unit fraction
  T2 vicreg    variance/covariance on E itself: d x P (prediction: units loosen when d > units per batch - 1)
  T3 sigreg    (a) the SIGReg statistic of fixed mixtures D(K, d, rho) (no training): rho = between-unit share of
               the variance; (b) inv + lambda SIGReg: lambda x d x K (prediction: harm falls with d and K)
  T4 dino      prototypes M x pi (uniform / Zipf): split and merge of units, by firing rate
Metrics on the final E: clusterability C = min_{j != k} |mu_j - mu_k|^2 / (2 max_k tr Sigma_k), between-unit
variance share rho, HDBSCAN units >= 0.8 (min_cluster_size 20, after std).

  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/theory/synthetic_free.py <t1|t2|t3a|t3|t4|all>
  .venv/bin/python scripts/theory/synthetic_free.py summary
Output stageA/analysis/synthetic_free.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "stageA" / "analysis" / "synthetic_free.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_PER, B, STEPS, LR = 100, 256, 3000, 0.05


# ---------------------------------------------------------------- data
def make(K, d, pi="uniform", sigma0=0.3, seed=0):
    """Labels (N_PER * K spikes in total, unit sizes proportional to pi) and the clustered initial embedding."""
    rng = np.random.default_rng(seed)
    p = np.ones(K) if pi == "uniform" else 1.0 / np.arange(1, K + 1)          # Zipf, exponent 1
    p = p / p.sum()
    n = np.maximum(5, np.round(p * N_PER * K).astype(int))
    y = np.repeat(np.arange(K), n)
    mu = rng.standard_normal((K, d))
    E = mu[y] + sigma0 * rng.standard_normal((len(y), d))
    return torch.tensor(y, device=DEV), torch.tensor(E, dtype=torch.float32, device=DEV), n / n.sum()


class Sampler:
    def __init__(self, y, P=None, seed=0):
        self.y, self.P = y.cpu().numpy(), P
        self.g = np.random.default_rng(seed)
        self.by = [np.where(self.y == k)[0] for k in range(self.y.max() + 1)]

    def batch(self):
        if self.P is None:
            return torch.tensor(self.g.integers(len(self.y), size=B), device=DEV)
        us = self.g.choice(len(self.by), self.P, replace=False)
        return torch.tensor(np.concatenate([self.g.choice(self.by[u], B // self.P) for u in us]), device=DEV)

    def partner(self, idx, omega):
        idx = idx.cpu().numpy()
        out = idx.copy()
        sw = self.g.random(len(idx)) < omega
        for i in np.where(sw)[0]:
            out[i] = self.g.choice(self.by[self.y[idx[i]]])
        return torch.tensor(out, device=DEV)


# ---------------------------------------------------------------- metrics
def metrics(E, y):
    from sklearn.cluster import HDBSCAN
    from sklearn.preprocessing import StandardScaler
    from evaluate import unit_accuracy
    X = E.detach().cpu().numpy().astype(np.float64)
    yy = y.cpu().numpy()
    K = yy.max() + 1
    mu = np.stack([X[yy == k].mean(0) for k in range(K)])
    tr = np.array([X[yy == k].var(0).sum() for k in range(K)])
    D = ((mu[:, None] - mu[None]) ** 2).sum(-1) + np.diag(np.full(K, np.inf))
    tot = X.var(0).sum()
    rho = float(((mu - X.mean(0)) ** 2).sum(1) @ np.bincount(yy, minlength=K) / len(yy) / tot)
    lab = HDBSCAN(min_cluster_size=20, copy=True).fit_predict(StandardScaler().fit_transform(X))
    acc = unit_accuracy(yy, lab)
    return dict(C=float(D.min() / (2 * tr.max())), C_med=float(np.median(D.min(1)) / (2 * np.median(tr))),
                rho=rho, units=int((acc >= 0.8).sum()), unit_acc=[round(float(a), 3) for a in acc])


# ---------------------------------------------------------------- objectives
def infonce(Ea, Eb, tau):
    za, zb = F.normalize(Ea, dim=1), F.normalize(Eb, dim=1)
    logits = za @ zb.t() / tau
    return F.cross_entropy(logits, torch.arange(len(za), device=DEV))


def vicreg(Ea, Eb):
    inv = F.mse_loss(Ea, Eb)
    loss = 25 * inv
    for x in (Ea, Eb):
        x = x - x.mean(0)
        std = torch.sqrt(x.var(0) + 1e-4)
        cov = x.t() @ x / (len(x) - 1)
        off = cov - torch.diag(torch.diag(cov))
        loss = loss + 25 * F.relu(1 - std).mean() / 2 + off.square().sum() / x.shape[1] / 2
    return loss


def run(obj, K=100, d=32, pi="uniform", P=None, omega=0.3, tau=0.1, lam=0.05, M=256, seed=0, steps=STEPS):
    torch.manual_seed(seed)
    y, E0, p = make(K, d, pi, seed=seed)
    E = torch.nn.Parameter(E0.clone())
    extra = {}
    if obj == "sigreg":
        from models import SIGReg
        sig = SIGReg().to(DEV)
    if obj == "dino":
        W = torch.nn.Parameter(torch.randn(M, d, device=DEV) / math.sqrt(d))
        center = torch.zeros(1, M, device=DEV)
        params = [E, W]
    else:
        params = [E]
    opt = torch.optim.Adam(params, lr=LR)
    S = Sampler(y, P, seed)
    shares = []
    for step in range(steps):
        i = S.batch()
        j = S.partner(i, omega)
        Ea, Eb = E[i], E[j]
        if obj == "infonce":
            loss = infonce(Ea, Eb, tau)
            if step >= steps - 200:                           # measured share of the repulsion on same-unit negatives
                with torch.no_grad():
                    za, zb = F.normalize(Ea, dim=1), F.normalize(Eb, dim=1)
                    s = za @ zb.t()
                    same = (y[i][:, None] == y[j][None]) & ~torch.eye(len(i), dtype=bool, device=DEV)
                    other = y[i][:, None] != y[j][None]
                    w = torch.softmax(s / tau, 1) * (~torch.eye(len(i), dtype=bool, device=DEV))
                    q = same.float().sum() / (same.float().sum() + other.float().sum())
                    s_in, s_out = s[same].mean(), s[other].mean()
                    pred = q * torch.exp(s_in / tau) / (q * torch.exp(s_in / tau) + (1 - q) * torch.exp(s_out / tau))
                    shares.append([float((w * same).sum() / w.sum()), float(pred), float(q), float(s_in), float(s_out)])
        elif obj == "vicreg":
            loss = vicreg(Ea, Eb)
        elif obj == "sigreg":
            c = (Ea + Eb) / 2
            inv = ((c - Ea).square().mean() + (c - Eb).square().mean()) / 2
            loss = (1 - lam) * inv + lam * sig(torch.cat([Ea, Eb]))
        elif obj == "dino":
            za, zb = F.normalize(Ea, dim=1), F.normalize(Eb, dim=1)
            Wn = F.normalize(W, dim=1)
            la, lb = za @ Wn.t(), zb @ Wn.t()
            with torch.no_grad():
                ta, tb = F.softmax((la - center) / 0.04, 1), F.softmax((lb - center) / 0.04, 1)
                center = 0.9 * center + 0.1 * torch.cat([la, lb]).mean(0, keepdim=True)
            loss = (-(ta * F.log_softmax(lb / 0.1, 1)).sum(1).mean() - (tb * F.log_softmax(la / 0.1, 1)).sum(1).mean()) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    r = dict(obj=obj, K=K, d=d, pi=pi, P=P, omega=omega, tau=tau, lam=lam, M=M, seed=seed, **metrics(E, y))
    r["init"] = {k: v for k, v in metrics(E0, y).items() if k != "unit_acc"}
    if shares:
        a = np.array(shares).mean(0)
        extra = dict(share_measured=a[0], share_pred=a[1], q=a[2], s_in=a[3], s_out=a[4])
    if obj == "dino":
        with torch.no_grad():
            assign = (F.normalize(E, dim=1) @ F.normalize(W, dim=1).t()).argmax(1).cpu().numpy()
        yy = y.cpu().numpy()
        split, merge = [], []
        for k in range(K):                                    # prototypes holding >= 10% of a unit
            c = np.bincount(assign[yy == k], minlength=M) / (yy == k).sum()
            split.append(int((c >= 0.1).sum()))
        for m in np.unique(assign):                           # units with >= 10% of a used prototype
            c = np.bincount(yy[assign == m], minlength=K) / (assign == m).sum()
            merge.append(int((c >= 0.1).sum()))
        owner = {}                                            # unit merged = shares its main prototype
        main = [np.bincount(assign[yy == k], minlength=M).argmax() for k in range(K)]
        for k, m in enumerate(main):
            owner.setdefault(m, []).append(k)
        extra.update(protos_used=int(len(np.unique(assign))), split_per_unit=split,
                     merged_unit=[int(len(owner[main[k]]) > 1) for k in range(K)],
                     unit_frac=[float(x) for x in p], mean_units_per_proto=float(np.mean(merge)))
    r.update(extra)
    return r


def sigreg_table():
    """T3(a): SIGReg statistic of fixed mixtures (no training), in the setting of T3: total covariance I.
    K unit means span m = min(K - 1, d) dimensions S (random orthonormal basis); inside S the between-unit
    covariance is exactly rho I_m (means whitened) and the within-unit noise has variance 1 - rho; outside S the
    noise has variance 1. rho = between-unit share of the variance inside S; a random direction u sees the
    between share rho |P_S u|^2, about rho m / d."""
    from models import SIGReg
    sig = SIGReg(num_slices=1024).to(DEV)
    rows = []
    g = torch.Generator(device="cpu").manual_seed(0)
    for K in (2, 3, 10, 30, 100):
        for d in (16, 64, 256):
            m = min(K - 1, d)
            Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
            Qs = Q[:, :m]
            for rho in (0.0, 0.3, 0.6, 0.9):
                n = 20000
                y = torch.randint(K, (n,), generator=g)
                c = torch.randn(K, m, generator=g)
                M = c[y] - c[y].mean(0)
                L = torch.linalg.cholesky(M.t() @ M / n + 1e-6 * torch.eye(m))
                M = M @ torch.linalg.inv(L).t()                     # between covariance exactly I_m
                Xs = math.sqrt(rho) * M + math.sqrt(1 - rho) * torch.randn(n, m, generator=g)
                X = Xs @ Qs.t() + (torch.randn(n, d, generator=g) @ (torch.eye(d) - Qs @ Qs.t()))
                vals = [float(sig(X.to(DEV))) for _ in range(5)]
                rows.append(dict(K=K, d=d, m=m, rho=rho, D=float(np.mean(vals)),
                                 pred_share=rho * m / d))
                print(rows[-1], flush=True)
    return rows


def save(key, val):
    import fcntl
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT.with_suffix(".lock"), "w") as lk:            # several parts run in parallel
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res[key] = val
        OUT.write_text(json.dumps(res, default=float))


def sweep(name, configs):
    rows = []
    t0 = time.time()
    for c in configs:
        r = run(**c)
        rows.append(r)
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                     if not isinstance(v, (list, dict))}, f"{time.time() - t0:.0f}s", flush=True)
    save(name, rows)


def main(which):
    if which in ("t1", "all"):
        sweep("t1", [dict(obj="infonce", tau=t, P=P, omega=w, seed=s)
                     for t in (0.05, 0.1, 0.2, 0.5, 1.0) for P in (None, 64, 16, 4) for w in (0.0, 0.3) for s in (0, 1)])
    if which in ("t2", "all"):
        sweep("t2", [dict(obj="vicreg", d=d, P=P, seed=s)
                     for d in (8, 16, 32, 64, 128, 256) for P in (None, 32, 8) for s in (0, 1)])
    if which in ("t3a", "all"):
        save("t3a", sigreg_table())
    if which in ("t3", "all"):
        sweep("t3", [dict(obj="sigreg", lam=l, d=d, K=K, seed=s)
                     for l in (0.01, 0.05, 0.2, 0.5, 0.9) for d in (16, 64, 256) for K in (3, 10, 100) for s in (0, 1)])
    if which in ("t4", "all"):
        sweep("t4", [dict(obj="dino", M=M, pi=pi, d=64, seed=s)
                     for M in (16, 64, 100, 256, 1024) for pi in ("uniform", "zipf") for s in (0, 1)])


if __name__ == "__main__":
    main(sys.argv[1])
