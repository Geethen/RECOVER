"""Plans round 1 of the adaptive national sample: which AlphaEarth blocks to read (no AlphaEarth reads here).

The plan continues the original sampling (workflow/inputs/embeddings_extract.py --scope sample: blocks of the
national candidate points, with roles from workflow/inputs/sample_points.py, and every candidate inside a chosen
block extracted), with these rules:

  * Blocks are the real AEF storage blocks (1024 px = 10,240 m, aligned to each 81,920 m tile's origin), keyed
    <zone>_<tile utm_west>_<tile utm_south>_<row>_<col>. The block keys of embeddings_extract.py are an approximate
    UTM grid and are offset from the real blocks.
  * Per bioregion, the blocks not yet read are taken in a spatially balanced random order (GRTS-type, reverse
    hierarchical): first the original frame (blocks that hold an old-field candidate, phase A), then the other
    candidate blocks (phase B).
  * Blocks are added until the bioregion meets the sufficiency targets, or its frame is exhausted (the reason is
    recorded):
      - at least 500 cropland points (2% quantile on about 10 order statistics)
      - at least 500 natural points expected to pass the 2% cropland cut (n natural x the region's kept share from
        results/crossval_bioregions.parquet; the median share where unknown). This is an estimate that is verified
        after extraction.
      - at least 200 old-field points (evaluation only; scoring natural land does not need them)
      - at least 20 blocks with the region's points (for the knndm folds)
      - reference availability: every point of a fixed check sample of the region's target points (old fields and
        natural candidates, whole frame) has at least 25 expected stable natural points and at least 25 converted
        points beyond the 3 km exclusion
    Points of other bioregions in a chosen block count for those regions too.
  * A candidate cropland frame under 1,000 points (500 would need half of it) triggers the pre-specified fallback:
    the cut is taken from the bioregion and the adjacent bioregions' cropland, and cropland is not sampled for.

Inputs:  data/extracted/points.parquet, data/extracted/aef/{sample,thicket}/points.parquet (blocks already read),
         results/crossval_bioregions.parquet (kept share per bioregion), the AEF tile index (cached by aef_loader)
Outputs: data/extracted/aef/sample2/ledger.parquet (one row per block: key, drawing bioregion, phase, GRTS rank,
         round, status), points_planned.parquet (points to extract, with block_key), plan_summary.csv, plan.json
Run:     pixi run python workflow/inputs/sample_round_plan.py [--seed 43] [--round 1]
"""
from __future__ import annotations

import paths
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

OUT = paths.EXTRACTED / "aef" / "sample2"
INDEX = Path.home() / ".cache" / "aef-loader" / "aef_index_source_coop.v2.parquet"
BLOCK_M, TILE_M = 10_240.0, 81_920.0
CROP_T, STABLE_T, ABAND_T, BLOCKS_T, REFS_T = 500, 500, 200, 20, 25
EXCL_M, CHECK_N = 3_000.0, 2_000


# --------------------------------------------------------------------------- real AEF blocks
def real_blocks(lon: np.ndarray, lat: np.ndarray, year: int = 2022) -> pd.DataFrame:
    """Tile + block window of every point, from the AEF index (tile containing the point in
    the point's own UTM zone)."""
    idx = pd.read_parquet(INDEX)
    idx = idx[(idx["year"] == year) & idx["utm_zone"].str.endswith("S")]
    zone = np.floor((lon + 180) / 6).astype(int) + 1
    out = pd.DataFrame({"tile_west": np.nan, "tile_south": np.nan, "tile_north": np.nan,
                        "row": -1, "col": -1, "zone": zone}, index=np.arange(len(lon)))
    for z in np.unique(zone):
        m = np.flatnonzero(zone == z)
        x, y = Transformer.from_crs(4326, 32700 + int(z), always_xy=True).transform(lon[m], lat[m])
        x, y = np.asarray(x), np.asarray(y)
        t = idx[idx["utm_zone"] == f"{z}S"].sort_values(["utm_west", "utm_south"])
        tw = np.full(len(m), np.nan)
        ts = np.full(len(m), np.nan)
        tn = np.full(len(m), np.nan)
        for w, s, e, n in t[["utm_west", "utm_south", "utm_east", "utm_north"]].to_numpy():
            inside = np.isnan(tw) & (x >= w) & (x < e) & (y > s) & (y <= n)
            tw[inside], ts[inside], tn[inside] = w, s, n
        ok = ~np.isnan(tw)
        out.loc[m, "tile_west"], out.loc[m, "tile_south"], out.loc[m, "tile_north"] = tw, ts, tn
        out.loc[m[ok], "col"] = ((x[ok] - tw[ok]) // BLOCK_M).astype(int)
        out.loc[m[ok], "row"] = ((tn[ok] - y[ok]) // BLOCK_M).astype(int)
    ok = out["row"] >= 0
    out["block_key"] = None
    out.loc[ok, "block_key"] = (out.loc[ok, "zone"].astype(str) + "_" + out.loc[ok, "tile_west"].astype(int).astype(str)
                                + "_" + out.loc[ok, "tile_south"].astype(int).astype(str) + "_"
                                + out.loc[ok, "row"].astype(str) + "_" + out.loc[ok, "col"].astype(str))
    return out


# --------------------------------------------------------------------------- GRTS-type order
def grts_order(xy: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Spatially balanced random order (GRTS-type, Stevens & Olsen 2004): randomly placed
    quadtree, a random permutation of the 4 quadrant labels at every node, then reverse
    hierarchical ordering (level-1 digit least significant), so every prefix is spread out."""
    n = len(xy)
    if n <= 1:
        return np.arange(n)
    lo, span = xy.min(0), (xy.max(0) - xy.min(0)).max() + 1.0
    side = 2 * span
    u = (xy - lo + rng.uniform(0, span, 2)) / side             # in [0, 1)
    L = int(np.ceil(np.log(n) / np.log(4))) + 4
    key = np.zeros(n)
    parent = np.zeros(n, dtype=np.int64)
    perms: dict[tuple[int, int], np.ndarray] = {}
    for lev in range(L):
        cells = np.floor(u * 2 ** (lev + 1)).astype(np.int64)
        q = 2 * (cells[:, 1] & 1) + (cells[:, 0] & 1)
        d = np.empty(n, dtype=np.int64)
        for p in np.unique(parent):
            m = parent == p
            if (lev, p) not in perms:
                perms[(lev, p)] = rng.permutation(4)
            d[m] = perms[(lev, p)][q[m]]
        key += d * 4.0 ** lev
        parent = parent * 4 + d
    key += rng.uniform(0, 1, n) * 4.0 ** L                      # ties: random
    return np.argsort(key, kind="stable")


# --------------------------------------------------------------------------- plan
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--crop-fallback-below", type=int, default=2 * CROP_T,
                    help="candidate cropland frame below this -> adjacent-cropland cut, cropland not chased")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    P = pd.read_parquet(paths.EXTRACTED / "points.parquet",
                        columns=["point_id", "lon", "lat", "x", "y", "role", "bioregion_id", "cultivated_test"])
    P = P[P["role"] != "other"].reset_index(drop=True)
    P["pid"] = "nat_" + P["point_id"].astype(str)
    P = pd.concat([P, real_blocks(P["lon"].to_numpy(), P["lat"].to_numpy())[["block_key"]]], axis=1)
    P = P[P["block_key"].notna()].reset_index(drop=True)
    P["crop"] = (P["role"] == "bad") & P["cultivated_test"].astype(bool)
    P["conv"] = P["role"] == "bad"
    P["nat"] = P["role"] == "good"
    P["ab"] = P["role"] == "unlabelled"
    bio = P["bioregion_id"].astype(int).to_numpy()

    have_pids = set()
    for sc in ("sample", "thicket"):
        f = paths.EXTRACTED / "aef" / sc / "points.parquet"
        if f.exists():
            have_pids |= set(pd.read_parquet(f, columns=["pid"])["pid"])
    have = P["pid"].isin(have_pids).to_numpy()
    blk_all_have = pd.Series(have).groupby(P["block_key"].to_numpy()).min()
    complete = set(blk_all_have[blk_all_have].index)            # every candidate already extracted
    print(f"candidates {len(P):,} in {P['block_key'].nunique():,} real blocks; already extracted "
          f"{int(have.sum()):,} points; complete blocks {len(complete):,}", flush=True)

    kept = {}
    dep = paths.RESULTS / "crossval_bioregions.parquet"
    if dep.exists():
        d = pd.read_parquet(dep)
        d = d[(d["rule"] == "dor_floor") & ~d["region"].str.contains("thicket")]
        kept = {int(r): float(k) for r, k in zip(d["region"], d["kept_share"])}
    kept_med = float(np.median(list(kept.values()))) if kept else 0.34

    selected = set(complete)          # blocks read (complete) or planned
    sel_pts = have.copy()             # points available after this round
    ledger, rows = [], []
    blocks_of = P.groupby("block_key").indices
    keyarr = P["block_key"].to_numpy()
    xy = P[["x", "y"]].to_numpy()
    F = {c: P[c].to_numpy(bool) for c in ("crop", "conv", "nat", "ab")}
    for b in sorted(np.unique(bio)):
        own = bio == b
        oi = np.flatnonzero(own)
        rng = np.random.default_rng([args.seed, int(b)])        # per-bioregion stream: order-independent
        kb = kept.get(int(b), kept_med)
        frame = {c: int(F[c][oi].sum()) for c in ("crop", "nat", "ab", "conv")}
        fallback = frame["crop"] < args.crop_fallback_below
        crop_t = 0 if fallback else CROP_T
        ab_t = min(ABAND_T, frame["ab"])
        # fixed check sample of target points (whole frame)
        tgt = oi[F["ab"][oi] | F["nat"][oi]]
        chk = tgt if len(tgt) <= CHECK_N else rng.choice(tgt, CHECK_N, replace=False)
        xy_chk = xy[chk]
        own_in_block = pd.Series(oi).groupby(keyarr[oi]).apply(np.asarray).to_dict()
        ab_blocks = set(keyarr[oi[F["ab"][oi]]])
        cand = sorted(set(own_in_block) - selected)
        A = [k for k in cand if k in ab_blocks]
        B = [k for k in cand if k not in ab_blocks]
        cxy = {k: xy[v].mean(0) for k, v in own_in_block.items()}
        order = []
        for ph, ks in (("A", A), ("B", B)):
            if ks:
                o = grts_order(np.array([cxy[k] for k in ks]), rng)
                order += [(ks[i], ph, r) for r, i in enumerate(o)]

        # incremental state over this bioregion's selected points
        cur = oi[sel_pts[oi]]
        s = {c: int(F[c][cur].sum()) for c in ("crop", "nat", "ab", "conv")}
        blk_set = set(keyarr[cur])
        s["blocks"] = len(blk_set)

        def refs_ok():
            m = oi[sel_pts[oi]]
            for col, need in (("nat", REFS_T / max(kb, 1e-3)), ("conv", REFS_T)):
                r = xy[m[F[col][m]]]
                if len(r) < need:
                    return False
                near = cKDTree(r).query_ball_point(xy_chk, EXCL_M, return_length=True)
                if (len(r) - near).min() < need:
                    return False
            return True

        def met():
            return (s["crop"] >= crop_t and s["nat"] * kb >= STABLE_T and s["ab"] >= ab_t
                    and s["blocks"] >= BLOCKS_T)

        added = 0
        i = 0
        while i < len(order) and not (met() and refs_ok()):
            k, ph, r = order[i]
            i += 1
            if k in selected:
                continue
            selected.add(k)
            new = own_in_block[k][~sel_pts[own_in_block[k]]]
            sel_pts[blocks_of[k]] = True
            for c in ("crop", "nat", "ab", "conv"):
                s[c] += int(F[c][new].sum())
            blk_set.add(k)
            s["blocks"] = len(blk_set)
            ledger.append({"block_key": k, "drawn_for_bioregion": int(b), "phase": ph, "grts_rank": r,
                           "round": args.round, "seed": args.seed,
                           "status": "planned_partial" if have[blocks_of[k]].any() else "planned"})
            added += 1
        ok_counts, ok_refs = met(), refs_ok()
        reasons = []
        if fallback:
            reasons.append(f"cropland frame {frame['crop']} < {args.crop_fallback_below}: adjacent-cropland cut (pre-specified)")
        if s["nat"] * kb < STABLE_T:
            reasons.append(f"natural frame exhausted: {s['nat']} naturals x kept {kb:.2f} = {s['nat'] * kb:.0f} < {STABLE_T}")
        if frame["ab"] < ABAND_T:
            reasons.append(f"abandoned frame {frame['ab']} < {ABAND_T}: evaluation only")
        if s["blocks"] < BLOCKS_T:
            reasons.append(f"only {s['blocks']} blocks in frame")
        if not ok_refs:
            reasons.append("some check points lack 25 refs beyond 3 km")
        rows.append({"bioregion": int(b), "kept_est": round(kb, 3), "kept_known": int(b) in kept,
                     "frame_crop": frame["crop"], "frame_nat": frame["nat"], "frame_ab": frame["ab"],
                     "blocks_added": added, "phaseB_used": any(o[1] == "B" for o in order[:i]),
                     **{f"after_{k}": v for k, v in s.items()},
                     "stable_est": int(s["nat"] * kb), "targets_met": ok_counts and ok_refs,
                     "reason": "; ".join(reasons)})
        print(f"bio {int(b):3d}: +{added:4d} blocks  crop {s['crop']:5d} nat {s['nat']:6d} (stable~{s['nat'] * kb:6.0f}) "
              f"ab {s['ab']:5d} blocks {s['blocks']:4d}  {'OK' if ok_counts and ok_refs else 'SHORT: ' + '; '.join(reasons)}",
              flush=True)

    L = pd.DataFrame(ledger)
    S = pd.DataFrame(rows)
    pts = P[P["block_key"].isin(set(L["block_key"])) & ~P["pid"].isin(have_pids)]
    pts = pts[["pid", "lon", "lat", "block_key", "role", "bioregion_id"]].reset_index(drop=True)
    pts["kind"] = "national"
    L.to_parquet(out / "ledger.parquet", index=False)
    pts.to_parquet(out / "points_planned.parquet", index=False)
    S.to_csv(out / "plan_summary.csv", index=False)
    n_blocks = len(L)
    est_h = n_blocks * 524 / 498 / 60
    info = {"round": args.round, "seed": args.seed, "new_blocks": n_blocks,
            "partial_blocks": int((L["status"] == "planned_partial").sum()) if n_blocks else 0,
            "new_points": len(pts), "points_by_role": pts["role"].value_counts().to_dict(),
            "est_hours_9_years": round(est_h, 1), "bioregions_short": S.loc[~S["targets_met"], "bioregion"].tolist()}
    (out / "plan.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
