"""One-time inputs for the local (stage 2) tuning: a fixed sample of old-field cells, and a 1 km cell-rule check.

1. The reported old-field pixel population as workflow/numbers/headline_numbers.py defines it (SANLC 2022 class 1
   or 2, a trajectory class, reported bioregion), counted per 1 km cell.
2. A fixed sample of cells: 4,000 cells drawn with probability proportional to their pixel count (seeded),
   and up to N_REP = 16 pixels per cell with their 2022 embeddings. Each sampled pixel stands for
   (cell pixels / sampled pixels) pixels; the sampled cells are weighted equally (PPS), so a plain mean over
   cells of the per-cell share is an unbiased area share.
3. Diagnostic of the 1 km cell rule with the deployed pools (counting only, every cell of the population):
   share of pixels whose cell has a local ring (>= 25 stable and >= 25 converted references) when the ring's
   inner radius is (a) the exclusion + half the cell diagonal (deployed, every pixel of the cell keeps 25
   beyond its own 3 km) or (b) the exclusion only, measured from the cell centre; plus the share of pixels
   that under (b) would have fewer than 25 references of a pool beyond their own 3 km (they would fall back
   to the bioregion score).
Inputs: data/extracted/aef/abandoned/ (points and 2022 embeddings), results/trajectory_gpp_svh_hr.parquet, the
national sample read by scorer.national(2022).
Outputs: results/tuning/stage2_cells_2022.parquet (the cell sample, read by stage2_local.py);
workflow/tuning/cell_rule_diagnostic.json (the diagnostic).
Run: pixi run python workflow/tuning/stage2_inputs.py      (options: --diag, --sample)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
import paths
import scorer  # noqa: E402
import shared  # noqa: E402
from shared import EMB  # noqa: E402

AEF = paths.EXTRACTED / "aef" / "abandoned"
N_CELLS, N_REP, CELL = 4000, 16, 1000.0
STEPS = (8, 10, 12, 16, 20, 25, 30, 40, 50)


def population():
    pts = pd.read_parquet(AEF / "points.parquet", columns=["pid", "x", "y", "lon", "lat", "bioregion_id", "sanlc_2022"])
    pts["lon5"], pts["lat5"] = np.round(pts.lon, 5), np.round(pts.lat, 5)
    tr = pd.read_parquet(paths.RESULTS / "trajectory_gpp_svh_hr.parquet", columns=["lon5", "lat5", "traj_class"])
    d = pts.drop(columns=["lon", "lat"]).merge(tr, on=["lon5", "lat5"], how="inner").drop(columns=["lon5", "lat5"])
    d = d[d.sanlc_2022.isin([1, 2]) & d.traj_class.notna() & d.bioregion_id.notna()]
    d = d[~d.bioregion_id.astype(int).isin(list(scorer.SKIP))].reset_index(drop=True)
    d["cell"] = np.floor(d.x / CELL).astype(np.int64) * 10_000_000 + np.floor(d.y / CELL).astype(np.int64)
    return d[["pid", "x", "y", "bioregion_id", "cell"]]


def ring_counts(tree, cen, R, inner):
    return tree.query_ball_point(cen, R, return_length=True) - tree.query_ball_point(cen, inner, return_length=True)


def ring_radius(tg, tc, cen, inner, k=25):
    r = np.full(len(cen), np.nan)
    todo = np.ones(len(cen), bool)
    for R in STEPS:
        i = np.flatnonzero(todo)
        if not len(i):
            break
        ok = (ring_counts(tg, cen[i], R * 1e3, inner) >= k) & (ring_counts(tc, cen[i], R * 1e3, inner) >= k)
        r[i[ok]] = R
        todo[i[ok]] = False
    return r


def main(diag_only=False, sample_only=False):
    d = population()
    cells = d.groupby("cell").agg(n_px=("pid", "size"), bioregion_id=("bioregion_id", "first"),
                                  x=("x", "mean"), y=("y", "mean")).reset_index()
    cells["cx"] = (np.floor(cells.x / CELL) + 0.5) * CELL          # every pixel of a cell has the same floor
    cells["cy"] = (np.floor(cells.y / CELL) + 0.5) * CELL
    print(f"population: {len(d):,} px in {len(cells):,} cells", flush=True)

    if sample_only:
        return sample(d, cells)
    # ---- 3. cell-rule diagnostic with the deployed pools (2022)
    N = scorer.national(2022)
    diag = {"inner_padded_km": round((scorer.EXCL + CELL * np.sqrt(2) / 2) / 1e3, 3), "inner_centre_km": scorer.EXCL / 1e3,
            "bioregions": {}}
    tot = {"padded": 0, "centre": 0, "centre_short": 0, "n": 0}
    pix_short_tot = 0
    for b, cb in cells.groupby("bioregion_id"):
        df = N[N.bioregion_id == b]
        role, iav = df.role.to_numpy(), df.iav.to_numpy(float)
        crop = df.cultivated_test.to_numpy().astype(bool) & (role == "bad")
        if (role == "good").sum() < 40 or crop.sum() < 40:
            continue
        st = (role == "good") & (iav <= np.nanquantile(iav[crop], scorer.CUT)) & scorer.far_from_old(df.d_old_m)
        xy = df[["x", "y"]].to_numpy()
        tg, tc = cKDTree(xy[st]), cKDTree(xy[role == "bad"])
        cen = cb[["cx", "cy"]].to_numpy()
        ra = ring_radius(tg, tc, cen, scorer.EXCL + CELL * np.sqrt(2) / 2)
        rb = ring_radius(tg, tc, cen, scorer.EXCL)
        w = cb.n_px.to_numpy()
        # pixels of (b)-covered cells that keep < 25 refs beyond their own 3 km inside the ring
        px = d[d.cell.isin(cb.cell[np.isfinite(rb)])]
        short = 0
        n_cov = len(px)
        if len(px) > 5000:              # estimate from a random subsample of the covered pixels
            px = px.sample(5000, random_state=int(b))
        if len(px):
            rmap = dict(zip(cb.cell, rb))
            cenmap = dict(zip(cb.cell, map(tuple, cen)))
            pc = np.array([cenmap[c] for c in px.cell])
            R = np.array([rmap[c] for c in px.cell]) * 1e3
            pxy = px[["x", "y"]].to_numpy()
            ok = np.ones(len(px), bool)
            for t, P in ((tg, xy[st]), (tc, xy[role == "bad"])):
                for Rv in np.unique(R):
                    i = np.flatnonzero(R == Rv)
                    inring = t.query_ball_point(pc[i], Rv)
                    cnt = np.array([int((np.hypot(*(P[j] - pxy[ii]).T) > scorer.EXCL).sum()) if len(j) else 0
                                    for ii, j in zip(i, inring)])
                    ok[i] &= cnt >= 25
            short = int(round((~ok).mean() * n_cov))
        pix_short_tot += short
        diag["bioregions"][int(b)] = {"px": int(w.sum()), "padded": float(w[np.isfinite(ra)].sum() / w.sum()),
                                      "centre": float(w[np.isfinite(rb)].sum() / w.sum()),
                                      "centre_short_px": short,
                                      "median_r_padded": float(np.nanmedian(np.repeat(ra, w))) if np.isfinite(ra).any() else None,
                                      "median_r_centre": float(np.nanmedian(np.repeat(rb, w))) if np.isfinite(rb).any() else None}
        tot["padded"] += int(w[np.isfinite(ra)].sum())
        tot["centre"] += int(w[np.isfinite(rb)].sum())
        tot["n"] += int(w.sum())
    diag["overall"] = {"pixels": tot["n"], "local_share_padded": tot["padded"] / tot["n"],
                       "local_share_centre": tot["centre"] / tot["n"],
                       "centre_pixels_short_of_25": pix_short_tot,
                       "centre_local_share_after_fallback": (tot["centre"] - pix_short_tot) / tot["n"]}
    (HERE / "cell_rule_diagnostic.json").write_text(json.dumps(diag, indent=1))
    print(json.dumps(diag["overall"], indent=1), flush=True)
    if diag_only:
        return

    sample(d, cells)


def sample(d, cells):
    # ---- 2. fixed PPS sample of cells and pixels
    rng = np.random.default_rng([shared.SEED, 2022, 1108])
    p = cells.n_px.to_numpy(float) / cells.n_px.sum()
    pick = np.sort(rng.choice(len(cells), N_CELLS, replace=False, p=p))
    sc = cells.iloc[pick]
    sp = d[d.cell.isin(sc.cell)]
    sp = sp.sample(frac=1.0, random_state=1108).groupby("cell").head(N_REP)
    want = set(sp.pid)
    parts = []
    for s in sorted(glob.glob(str(AEF / "2022_*.parquet"))):
        if "tmp" in s:
            continue
        e = pd.read_parquet(s, columns=["pid"])
        m = e.pid.isin(want).to_numpy()
        if m.any():
            parts.append(pd.read_parquet(s).loc[m, ["pid", *EMB]])
    E = pd.concat(parts, ignore_index=True)
    out = sp.merge(E, on="pid", how="inner").merge(sc[["cell", "n_px", "cx", "cy"]], on="cell")
    out.to_parquet(paths.TUNING / "stage2_cells_2022.parquet", index=False)
    print(f"sample: {out.cell.nunique():,} cells, {len(out):,} px", flush=True)


if __name__ == "__main__":
    main(diag_only="--diag" in sys.argv, sample_only="--sample" in sys.argv)
