"""
Stage A diagnostics on trained checkpoints (no retraining).

  python scripts/stage_a_diagnostics.py --root stageA --tag cmp6 --out stageA/diagnostics

1. kNN ceiling decomposition (static session, no drift)
   Per-unit kNN accuracy (reference = first 80% of time, query = last 20%) for PCA and the
   embeddings, related to unit properties: SNR, distance to the nearest other unit, waveform
   similarity to the nearest unit, position outside the probe. Also: are errors made on the
   same units by every method, and do misassigned spikes go to the spatially nearest unit?
     same hard units for all methods, tied to SNR / neighbours  -> data-limited ceiling
     different hard units per method                            -> method-limited

2. Noise-shortcut test (does the embedding encode the recorded noise realisation?)
   Two spikes of the same unit get the SAME extra background-noise snippet vs DIFFERENT
   snippets. If the encoder keys on noise, sharing it raises their similarity. Reported
   relative to the unit-level separation (same-unit minus different-unit similarity).

3. Peak-column predictability (peak-origin shortcut)
   Linear probe: embedding -> which of the probe's x columns holds the peak channel.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def knn_predict(Z_ref, y_ref, Z_q, k=5, chunk=4096):
    A = Z_ref / (np.linalg.norm(Z_ref, axis=1, keepdims=True) + 1e-8)
    out = []
    for s in range(0, len(Z_q), chunk):
        q = Z_q[s:s + chunk]
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
        nn = np.argpartition(-(q @ A.T), k, axis=1)[:, :k]
        out.append(np.array([np.bincount(v).argmax() for v in y_ref[nn]]))
    return np.concatenate(out)


def unit_properties(sc, idx, y):
    """Per GT unit: SNR, nearest-unit distance, waveform similarity to nearest unit, outside probe."""
    locs = sc.channel_locations
    n_ch, J, T = len(locs), sc.info["jitter"], sc.info["T"]
    units = np.unique(y)
    gt = np.asarray(sc.gt_loc)
    amp = np.asarray(sc.amp)
    # mean waveform in absolute channel space (peak-to-peak per channel) -> spatial footprint
    foot = np.zeros((len(units), n_ch), np.float32)
    wave = np.zeros((len(units), n_ch * T), np.float32)
    for k, u in enumerate(units):
        sel = idx[y == u][:200]
        acc = np.zeros((T, n_ch), np.float32)
        for i in sel:
            m = int(sc.n_ch[i])
            ch = np.asarray(sc.chan_idx[i, :m])
            acc[:, ch] += np.asarray(sc.wf[i, J:J + T, :m], np.float32)
        acc /= len(sel)
        wave[k] = acc.T.ravel()
        foot[k] = np.ptp(acc, axis=0)
    loc = np.stack([np.median(gt[idx[y == u]], 0) for u in units])
    d = np.linalg.norm(loc[:, None] - loc[None], axis=2)
    np.fill_diagonal(d, np.inf)
    wn = wave / (np.linalg.norm(wave, axis=1, keepdims=True) + 1e-8)
    cs = wn @ wn.T
    np.fill_diagonal(cs, -np.inf)
    xs = locs[:, 0]
    return dict(units=units, loc=loc,
                snr=np.array([np.median(amp[idx[y == u]]) for u in units]),
                nn_dist=d.min(1), nn_unit=units[d.argmin(1)],
                wave_sim=cs.max(1), wave_nn_unit=units[cs.argmax(1)],
                outside_x=(loc[:, 0] < xs.min()) | (loc[:, 0] > xs.max()),
                n=np.array([(y == u).sum() for u in units]))


def ceiling_analysis(root, runs, device, max_spikes):
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from evaluate import collect_views, embed, pca_features
    from train import load_encoder

    cache = SpikeCache(Path(root) / "static")
    sc = cache.sessions[cache.session_ids[0]]
    feats, lab_ref = {}, None
    for name, (ckpt, origin) in runs.items():
        ds = EvalSpikeDataset(cache, origin=origin)
        wf, xy, mask, lab = collect_views(ds, max_n=max_spikes)
        if lab_ref is None:
            lab_ref = lab
            ref = lab["frame"] < np.quantile(lab["frame"], 0.8)
            feats["pca"] = pca_features(sc, lab["index"], ref)
        assert np.array_equal(lab["index"], lab_ref["index"])
        enc, _ = load_encoder(ckpt, device)
        feats[name] = embed(enc, wf, xy, mask, device)

    y, frame, idx = lab_ref["global_id"], lab_ref["frame"], lab_ref["index"]
    ref = frame < np.quantile(frame, 0.8)
    qry = ~ref
    P = unit_properties(sc, idx, y)
    units = P["units"]
    nn_of = dict(zip(units, P["nn_unit"]))
    rows, per_unit = {}, {}
    for name, Z in feats.items():
        pred = knn_predict(Z[ref], y[ref], Z[qry])
        yq = y[qry]
        acc_u = np.array([np.mean(pred[yq == u] == u) if np.any(yq == u) else np.nan for u in units])
        wrong = pred != yq
        to_nn = np.mean([pred[i] == nn_of[yq[i]] for i in np.where(wrong)[0]]) if wrong.any() else np.nan
        per_unit[name] = acc_u
        rows[name] = dict(knn=float(np.mean(pred == yq)), err_to_nearest_unit=float(to_nn))
    return P, per_unit, rows


def report_ceiling(P, per_unit, rows):
    names = list(per_unit)
    print("\n=== 1. kNN ceiling decomposition (static, per unit) ===")
    print(f"{len(P['units'])} units; query spikes = last 20% of time")
    for n in names:
        print(f"  {n:22s} kNN {rows[n]['knn']:.3f} | errors assigned to the spatially nearest unit: "
              f"{rows[n]['err_to_nearest_unit']:.0%}")

    ok = ~np.isnan(np.stack([per_unit[n] for n in names])).any(0)
    snr_q = np.quantile(P["snr"][ok], [0.25, 0.5, 0.75])
    bins = np.digitize(P["snr"], snr_q)
    print("\n  per-unit kNN accuracy by SNR quartile (median peak amplitude / noise):")
    print("  " + f"{'quartile':>12s} " + " ".join(f"{n[:14]:>14s}" for n in names))
    for b in range(4):
        m = ok & (bins == b)
        lo = P["snr"][m].min(); hi = P["snr"][m].max()
        print("  " + f"{f'{lo:.1f}-{hi:.1f}':>12s} " + " ".join(f"{np.mean(per_unit[n][m]):14.3f}" for n in names))

    near = P["nn_dist"] < np.quantile(P["nn_dist"][ok], 0.25)
    sim = P["wave_sim"] > np.quantile(P["wave_sim"][ok], 0.75)
    print("\n  per-unit kNN accuracy by neighbourhood:")
    for label, m in [("nearest unit < 25th pct distance", near), ("other units", ~near),
                     ("waveform sim to nearest > 75th pct", sim), ("other units", ~sim),
                     ("outside probe x-span", P["outside_x"]), ("inside x-span", ~P["outside_x"])]:
        m = m & ok
        print(f"    {label:36s} (n={m.sum():3d}) " + " ".join(f"{n[:10]} {np.mean(per_unit[n][m]):.3f}" for n in names))

    print("\n  correlation of per-unit accuracy with unit properties (Spearman):")
    from scipy.stats import spearmanr
    for n in names:
        a = per_unit[n][ok]
        print(f"    {n:22s} SNR {spearmanr(a, P['snr'][ok])[0]:+.2f} | nn distance {spearmanr(a, P['nn_dist'][ok])[0]:+.2f} "
              f"| waveform sim {spearmanr(a, P['wave_sim'][ok])[0]:+.2f}")

    print("\n  do the methods fail on the same units? (hard = per-unit accuracy < 0.7)")
    hard = {n: set(P["units"][ok][per_unit[n][ok] < 0.7]) for n in names}
    for n in names:
        others = [m for m in names if m != n]
        inter = [len(hard[n] & hard[m]) / max(len(hard[n] | hard[m]), 1) for m in others]
        print(f"    {n:22s} {len(hard[n]):3d} hard units | Jaccard with others: "
              + " ".join(f"{m[:10]} {j:.2f}" for m, j in zip(others, inter)))
    print("    Spearman of per-unit accuracy, PCA vs each embedding: "
          + " ".join(f"{n[:14]} {spearmanr(per_unit['pca'][ok], per_unit[n][ok])[0]:+.2f}" for n in names if n != "pca"))
    allhard = set.intersection(*hard.values())
    return dict(hard_units_all_methods=sorted(int(u) for u in allhard))


def noise_shortcut(root, runs, device, n_pairs=1500, seed=0):
    """Same-unit spike pairs + extra noise: shared snippet vs independent snippets."""
    import torch
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from evaluate import embed
    from spike_views import collate

    rng = np.random.default_rng(seed)
    cache = SpikeCache(Path(root) / "static")
    sc = cache.sessions[cache.session_ids[0]]
    y = np.asarray(sc.global_id)
    units = np.unique(y)
    bank, clean = sc.noise_bank, sc.noise_clean
    pairs = []
    while len(pairs) < n_pairs:
        u = rng.choice(units)
        cand = np.where(y == u)[0]
        if len(cand) < 2:
            continue
        a, b = rng.choice(cand, 2, replace=False)
        v = rng.choice(units[units != u])
        c = rng.choice(np.where(y == v)[0])
        pairs.append((a, b, c, int(rng.integers(len(bank))), int(rng.integers(len(bank)))))

    out = {}
    for name, (ckpt, origin) in runs.items():
        from train import load_encoder
        enc, _ = load_encoder(ckpt, device)
        gen = EvalSpikeDataset(cache, origin=origin).gens[cache.session_ids[0]]

        def view(i, nb):
            x = sc.superset(int(i), origin)
            if nb is not None:
                x["wf"] = x["wf"] + np.asarray(bank[nb][:, x["chan_idx"]], np.float32)
            return gen.inference_view(x)

        V = {k: [] for k in ("a_s", "b_s", "a_i", "b_i", "c")}
        for a, b, c, n1, n2 in pairs:
            V["a_s"].append(view(a, n1)); V["b_s"].append(view(b, n1))     # shared extra noise
            V["a_i"].append(view(a, n1)); V["b_i"].append(view(b, n2))     # independent extra noise
            V["c"].append(view(c, n2))                                      # other unit
        E = {k: embed(enc, *collate(v, gen.Cg), device) for k, v in V.items()}
        E = {k: v / np.linalg.norm(v, axis=1, keepdims=True) for k, v in E.items()}
        cos = lambda p, q: float(np.mean(np.sum(E[p] * E[q], 1)))
        shared, indep, other = cos("a_s", "b_s"), cos("a_i", "b_i"), cos("a_i", "c")
        out[name] = dict(same_unit_shared_noise=shared, same_unit_indep_noise=indep,
                         other_unit=other, noise_effect=shared - indep,
                         unit_separation=indep - other,
                         noise_effect_rel=(shared - indep) / max(indep - other, 1e-6))
    print("\n=== 2. noise-shortcut test (static; cosine similarity of embeddings) ===")
    print(f"  {'run':22s} {'same unit, shared noise':>24s} {'same unit, indep noise':>23s} {'other unit':>11s} "
          f"{'noise effect':>13s} {'/ unit separation':>18s}")
    for n, r in out.items():
        print(f"  {n:22s} {r['same_unit_shared_noise']:24.3f} {r['same_unit_indep_noise']:23.3f} {r['other_unit']:11.3f} "
              f"{r['noise_effect']:+13.3f} {r['noise_effect_rel']:18.2f}")
    return out


def column_probe(root, runs, device, max_spikes):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from evaluate import collect_views, embed
    from train import load_encoder

    cache = SpikeCache(Path(root) / "static")
    sc = cache.sessions[cache.session_ids[0]]
    cols = np.unique(sc.channel_locations[:, 0])
    out = {}
    for name, (ckpt, origin) in runs.items():
        wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin=origin), max_n=max_spikes)
        enc, _ = load_encoder(ckpt, device)
        Z = StandardScaler().fit_transform(embed(enc, wf, xy, mask, device))
        col = np.searchsorted(cols, sc.channel_locations[np.asarray(sc.peak_ch)[lab["index"]], 0])
        tr = lab["frame"] < np.quantile(lab["frame"], 0.8)
        clf = LogisticRegression(max_iter=2000).fit(Z[tr], col[tr])
        out[name] = float(clf.score(Z[~tr], col[~tr]))
    chance = float(np.max(np.bincount(col)) / len(col))
    print(f"\n=== 3. peak-column linear probe (static; {len(cols)} columns, majority-class rate {chance:.2f}) ===")
    for n, a in out.items():
        print(f"  {n:22s} accuracy {a:.3f}")
    return dict(chance=chance, accuracy=out)


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="stageA")
    ap.add_argument("--tag", default="cmp6")
    ap.add_argument("--seed", type=int, default=0, help="which training seed's checkpoints")
    ap.add_argument("--out", default="stageA/diagnostics")
    ap.add_argument("--max-spikes", type=int, default=20000)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R = Path(a.root) / "runs"
    run = lambda m, o: (str(R / f"{m}_{o}_{'probe' if o == 'peak' else 'neuron'}_s{a.seed}_{a.tag}" / "encoder.pt"), o)

    candidates = {f"{m}/com": run(m, "com") for m in ("dino", "vicreg", "lejepa")}
    P, per_unit, rows = ceiling_analysis(a.root, candidates, dev, a.max_spikes)
    hard = report_ceiling(P, per_unit, rows)

    all_runs = {f"{m}/{o}": run(m, o) for o in ("com", "peak")
                for m in ("dino", "dino-sk", "simclr", "dcl", "vicreg", "lejepa")}
    noise = noise_shortcut(a.root, all_runs, dev)
    column = column_probe(a.root, all_runs, dev, 5000)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"diagnostics_s{a.seed}_{a.tag}.json").write_text(json.dumps(dict(
        knn=rows, hard=hard, noise_shortcut=noise, column_probe=column,
        per_unit={n: v.tolist() for n, v in per_unit.items()},
        unit_properties={k: np.asarray(v).tolist() for k, v in P.items()}), indent=2, default=float))
