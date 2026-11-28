#!/usr/bin/env python
"""compare_full_runs.py

Compare two runs (old vs new) of the condition-scoring pipeline and write a
JSON diff summary.

Two input shapes are supported:

  * default ("full") mode: each --*-dir contains
        condition.parquet         (stand-year table, keyed by poly_id, year)
        pixel_condition.parquet   (pixel-year table, keyed by poly_id, year,
                                    pixel_id)
        threshold.json            (optional)

  * --raw mode: each --*-dir contains the raw loop checkpoint tables, named
    either
        stands.parquet / pix.parquet
    or
        _04_checkpoint_stands.parquet / _04_checkpoint_pix.parquet
    (auto-detected independently per directory). These lack the
    threshold/condition columns that the full mode has.

Usage:
    python compare_full_runs.py --old-dir DIR --new-dir DIR --out results.json [--raw]

Notes on approach (see also inline comments):
  * All "shared numeric column" diff stats treat NaN == NaN as equal, and
    separately report a NaN-pattern-mismatch count (one side NaN, other not).
  * The pixel table can be ~18M rows. We only read the columns we need
    (join keys + shared numeric columns), and map the string poly_id column
    to a small integer code (shared across both runs) before sorting/joining
    so that the heavy lifting is done on cheap integer arrays.
  * Rows are compared "row-for-row" after a stable sort by key. This is
    valid even in the presence of duplicate keys, since duplicate rows for
    the same key are documented to be identical copies of the same
    pixel/stand-year. If the sorted key sequences don't match exactly
    (different length, or any positional key mismatch), we fall back to
    dedup-by-key (keep first) + an outer join on the key, and report that
    the fallback path was used along with counts of keys that are only in
    one side.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.types as patypes

STAND_KEY = ["poly_id", "year"]
PIXEL_KEY = ["poly_id", "year", "pixel_id"]

GOOD_POOR = {"good_condition", "poor_condition"}


# ---------------------------------------------------------------------------
# small generic helpers
# ---------------------------------------------------------------------------

def pf_schema(path: Path):
    return pq.ParquetFile(str(path)).schema_arrow


def pf_columns(path: Path) -> list[str]:
    return list(pf_schema(path).names)


def pf_rowcount(path: Path) -> int:
    return pq.ParquetFile(str(path)).metadata.num_rows


def shared_numeric_columns(path_a: Path, path_b: Path, exclude: Iterable[str]) -> list[str]:
    """Numeric (int/float/bool) columns present with numeric type in both files."""
    schema_a = pf_schema(path_a)
    schema_b = {f.name: f.type for f in pf_schema(path_b)}
    exclude = set(exclude)
    cols = []
    for f in schema_a:
        if f.name in exclude:
            continue
        if f.name not in schema_b:
            continue
        t_a, t_b = f.type, schema_b[f.name]
        is_num_a = patypes.is_integer(t_a) or patypes.is_floating(t_a) or patypes.is_boolean(t_a)
        is_num_b = patypes.is_integer(t_b) or patypes.is_floating(t_b) or patypes.is_boolean(t_b)
        if is_num_a and is_num_b:
            cols.append(f.name)
    return cols


def is_string_series(s: pd.Series) -> bool:
    dt = str(s.dtype)
    return dt == "object" or dt.startswith("string") or dt.startswith("large_string")


def sanitize(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays to native python and NaN/inf to None
    so the result is valid JSON."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def fmt(x: Any, spec: str = ".6g") -> str:
    if x is None:
        return "NA"
    try:
        return format(x, spec)
    except (TypeError, ValueError):
        return str(x)


# ---------------------------------------------------------------------------
# file resolution
# ---------------------------------------------------------------------------

def resolve_raw_files(dir_: Path) -> tuple[Path, Path]:
    candidates = [
        ("stands.parquet", "pix.parquet"),
        ("_04_checkpoint_stands.parquet", "_04_checkpoint_pix.parquet"),
    ]
    for stands_name, pix_name in candidates:
        sp, pp = dir_ / stands_name, dir_ / pix_name
        if sp.exists() and pp.exists():
            return sp, pp
    raise FileNotFoundError(
        f"No recognizable raw stands/pix parquet pair found in {dir_} "
        f"(looked for stands.parquet/pix.parquet and "
        f"_04_checkpoint_stands.parquet/_04_checkpoint_pix.parquet)"
    )


def resolve_full_files(dir_: Path) -> tuple[Path, Path, Optional[Path]]:
    stands = dir_ / "condition.parquet"
    pix = dir_ / "pixel_condition.parquet"
    if not stands.exists():
        raise FileNotFoundError(f"Missing {stands}")
    if not pix.exists():
        raise FileNotFoundError(f"Missing {pix}")
    thresh = dir_ / "threshold.json"
    return stands, pix, (thresh if thresh.exists() else None)


# ---------------------------------------------------------------------------
# core alignment: sort-and-compare with dedup+join fallback
# ---------------------------------------------------------------------------

def build_comparable(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    key_cols: list[str],
    other_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (aligned_old, aligned_new, meta).

    aligned_old / aligned_new have identical length and row order, and
    contain key_cols + other_cols (whichever of other_cols are present in
    both inputs). meta documents row counts, duplicate-key counts, and
    whether the fast row-for-row path or the dedup+join fallback was used.
    """
    cols_wanted = list(dict.fromkeys(list(key_cols) + list(other_cols)))
    old_df = old_df[[c for c in cols_wanted if c in old_df.columns]].reset_index(drop=True)
    new_df = new_df[[c for c in cols_wanted if c in new_df.columns]].reset_index(drop=True)

    meta: dict = {
        "old_rows": int(len(old_df)),
        "new_rows": int(len(new_df)),
    }

    # Build cheap integer sort/compare keys for any string key columns
    # (shared category mapping across both runs -> equal code <=> equal string).
    sort_cols = []
    for kc in key_cols:
        if is_string_series(old_df[kc]):
            combined = pd.concat([old_df[kc], new_df[kc]], ignore_index=True).unique()
            code_col = f"__{kc}_code"
            old_df[code_col] = pd.Categorical(old_df[kc], categories=combined).codes
            new_df[code_col] = pd.Categorical(new_df[kc], categories=combined).codes
            sort_cols.append(code_col)
        else:
            sort_cols.append(kc)

    old_sorted = old_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    new_sorted = new_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    old_distinct = int(len(old_sorted.drop_duplicates(subset=sort_cols)))
    new_distinct = int(len(new_sorted.drop_duplicates(subset=sort_cols)))
    meta["old_distinct_keys"] = old_distinct
    meta["new_distinct_keys"] = new_distinct
    meta["old_duplicate_rows"] = int(len(old_sorted) - old_distinct)
    meta["new_duplicate_rows"] = int(len(new_sorted) - new_distinct)

    same_len = len(old_sorted) == len(new_sorted)
    key_match = same_len and all(
        np.array_equal(old_sorted[c].to_numpy(), new_sorted[c].to_numpy()) for c in sort_cols
    )

    key_out_names = list(key_cols)
    other_out_names = [c for c in other_cols if c in old_df.columns and c in new_df.columns]

    if key_match:
        meta.update(
            {
                "keys_identical": True,
                "row_for_row_alignment_used": True,
                "fallback_dedup_join_used": False,
                "n_only_in_old": 0,
                "n_only_in_new": 0,
            }
        )
        aligned_old = old_sorted[key_out_names + other_out_names].reset_index(drop=True)
        aligned_new = new_sorted[key_out_names + other_out_names].reset_index(drop=True)
        return aligned_old, aligned_new, meta

    # ---- fallback: dedup by key (identical duplicates assumed), then join ----
    old_dedup = old_sorted.drop_duplicates(subset=sort_cols, keep="first").reset_index(drop=True)
    new_dedup = new_sorted.drop_duplicates(subset=sort_cols, keep="first").reset_index(drop=True)

    merged = old_dedup.merge(
        new_dedup, on=sort_cols, how="outer", suffixes=("_old", "_new"), indicator=True
    )
    n_only_old = int((merged["_merge"] == "left_only").sum())
    n_only_new = int((merged["_merge"] == "right_only").sum())
    shared = merged[merged["_merge"] == "both"].reset_index(drop=True)

    meta.update(
        {
            "keys_identical": (n_only_old == 0 and n_only_new == 0),
            "row_for_row_alignment_used": False,
            "fallback_dedup_join_used": True,
            "n_only_in_old": n_only_old,
            "n_only_in_new": n_only_new,
            "n_shared_after_dedup": int(len(shared)),
        }
    )

    old_part = pd.DataFrame(index=shared.index)
    new_part = pd.DataFrame(index=shared.index)
    for kc in key_out_names:
        if kc in shared.columns:
            old_part[kc] = shared[kc]
            new_part[kc] = shared[kc]
        elif f"{kc}_old" in shared.columns:
            old_part[kc] = shared[f"{kc}_old"]
            new_part[kc] = shared[f"{kc}_new"]
        else:
            raise RuntimeError(f"key column {kc!r} not found after merge")
    for c in other_out_names:
        oc, nc = f"{c}_old", f"{c}_new"
        if oc in shared.columns and nc in shared.columns:
            old_part[c] = shared[oc]
            new_part[c] = shared[nc]
        elif c in shared.columns:
            # shouldn't normally happen (other_cols shared by construction) but be safe
            old_part[c] = shared[c]
            new_part[c] = shared[c]

    return old_part.reset_index(drop=True), new_part.reset_index(drop=True), meta


# ---------------------------------------------------------------------------
# per-column numeric diff stats (item 2)
# ---------------------------------------------------------------------------

def numeric_diff_stats(old: pd.Series, new: pd.Series) -> dict:
    old_v = old.astype("float64").to_numpy()
    new_v = new.astype("float64").to_numpy()

    isna_old = np.isnan(old_v)
    isna_new = np.isnan(new_v)
    nan_mismatch = int(np.count_nonzero(isna_old != isna_new))

    both_valid = ~isna_old & ~isna_new
    both_nan = isna_old & isna_new

    if both_valid.any():
        diff = np.abs(old_v[both_valid] - new_v[both_valid])
        equal_valid_count = int(np.count_nonzero(diff == 0))
    else:
        diff = np.array([], dtype="float64")
        equal_valid_count = 0

    n_identical_rows = int(both_nan.sum()) + equal_valid_count
    n_rows_differing = int(len(old_v) - n_identical_rows)

    return {
        "identical": n_rows_differing == 0,
        "max_abs_diff": float(np.max(diff)) if diff.size else 0.0,
        "mean_abs_diff": float(np.mean(diff)) if diff.size else 0.0,
        "p99_abs_diff": float(np.percentile(diff, 99)) if diff.size else 0.0,
        "n_rows_differing": n_rows_differing,
        "n_nan_pattern_mismatch": nan_mismatch,
        "n_compared": int(len(old_v)),
    }


# ---------------------------------------------------------------------------
# section 3: stands-only CI analysis
# ---------------------------------------------------------------------------

def summarize_dist(arr: np.ndarray) -> dict:
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": None, "median": None, "p90": None, "p99": None, "max": None, "n": 0}
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "n": int(arr.size),
    }


def pearson_r(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    mask = ~np.isnan(a) & ~np.isnan(b)
    if mask.sum() < 2:
        return None
    a, b = a[mask], b[mask]
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def compute_ci_analysis(old_df: pd.DataFrame, new_df: pd.DataFrame) -> dict:
    out: dict = {}
    for scope in ("local", "global"):
        lo, hi = f"ci_lo_{scope}", f"ci_hi_{scope}"
        if lo not in old_df.columns or hi not in old_df.columns or lo not in new_df.columns or hi not in new_df.columns:
            out[scope] = None
            continue
        old_lo = old_df[lo].astype("float64").to_numpy()
        old_hi = old_df[hi].astype("float64").to_numpy()
        new_lo = new_df[lo].astype("float64").to_numpy()
        new_hi = new_df[hi].astype("float64").to_numpy()
        old_w = old_hi - old_lo
        new_w = new_hi - new_lo
        out[scope] = {
            "ci_width_old_mean": float(np.nanmean(old_w)) if old_w.size else None,
            "ci_width_old_median": float(np.nanmedian(old_w)) if old_w.size else None,
            "ci_width_new_mean": float(np.nanmean(new_w)) if new_w.size else None,
            "ci_width_new_median": float(np.nanmedian(new_w)) if new_w.size else None,
            "abs_diff_ci_lo": summarize_dist(np.abs(old_lo - new_lo)),
            "abs_diff_ci_hi": summarize_dist(np.abs(old_hi - new_hi)),
            "pearson_r": {
                "ci_lo": pearson_r(old_lo, new_lo),
                "ci_hi": pearson_r(old_hi, new_hi),
                "ci_width": pearson_r(old_w, new_w),
            },
        }
    return out


# ---------------------------------------------------------------------------
# section 4: non-raw only condition / threshold / frac_poor analysis
# ---------------------------------------------------------------------------

def compute_condition_analysis(old_df: pd.DataFrame, new_df: pd.DataFrame) -> dict:
    out: dict = {}
    has_year = "year" in old_df.columns
    latest_year = int(old_df["year"].max()) if has_year and len(old_df) else None
    for scope in ("local", "global"):
        c = f"condition_{scope}"
        if c not in old_df.columns or c not in new_df.columns:
            out[scope] = None
            continue
        old_c = old_df[c].astype(str)
        new_c = new_df[c].astype(str)
        changed = old_c.to_numpy() != new_c.to_numpy()
        old_arr, new_arr = old_c.to_numpy(), new_c.to_numpy()
        is_gp_old = np.isin(old_arr, list(GOOD_POOR))
        is_gp_new = np.isin(new_arr, list(GOOD_POOR))
        flips = changed & is_gp_old & is_gp_new

        res: dict = {
            "crosstab_all": pd.crosstab(old_c, new_c).to_dict(orient="index"),
            "n_class_changes": int(changed.sum()),
            "n_good_poor_flips": int(flips.sum()),
        }

        if has_year:
            year_v = old_df["year"].to_numpy()
            mask_2022 = year_v == 2022
            if mask_2022.any():
                res["crosstab_year_2022"] = pd.crosstab(old_c[mask_2022], new_c[mask_2022]).to_dict(orient="index")
            else:
                res["crosstab_year_2022"] = {}
            mask_latest = year_v == latest_year
            res["crosstab_latest_year"] = {
                "year": latest_year,
                "crosstab": pd.crosstab(old_c[mask_latest], new_c[mask_latest]).to_dict(orient="index")
                if mask_latest.any()
                else {},
            }

        if "ref_role" in old_df.columns:
            res["changes_by_ref_role"] = old_df.loc[changed, "ref_role"].value_counts().to_dict()

        out[scope] = res
    return out


def compare_threshold_json(old_path: Optional[Path], new_path: Optional[Path]) -> Optional[dict]:
    if old_path is None or new_path is None or not old_path.exists() or not new_path.exists():
        return None
    with open(old_path) as f:
        old_t = json.load(f)
    with open(new_path) as f:
        new_t = json.load(f)

    out: dict = {}
    for scope in ("local", "global"):
        if scope not in old_t or scope not in new_t:
            out[scope] = None
            continue
        o, n = old_t[scope], new_t[scope]

        def _diff(a, b):
            if a is None or b is None:
                return None
            return b - a

        by_block_diff = {}
        blocks = set(o.get("by_block", {}) or {}) | set(n.get("by_block", {}) or {})
        for b in blocks:
            ov = (o.get("by_block") or {}).get(b)
            nv = (n.get("by_block") or {}).get(b)
            by_block_diff[b] = {"old": ov, "new": nv, "diff": _diff(ov, nv)}

        out[scope] = {
            "threshold_old": o.get("threshold"),
            "threshold_new": n.get("threshold"),
            "threshold_diff": _diff(o.get("threshold"), n.get("threshold")),
            "youden_j_old": o.get("youden_j"),
            "youden_j_new": n.get("youden_j"),
            "youden_j_diff": _diff(o.get("youden_j"), n.get("youden_j")),
            "by_block": by_block_diff,
        }
    return out


def compute_frac_poor_agreement(
    aligned_old_px: pd.DataFrame,
    aligned_new_px: pd.DataFrame,
    old_stands_all: pd.DataFrame,
    new_stands_all: pd.DataFrame,
) -> dict:
    """Fraction of pixel-years where (dor < stand's own-run threshold) differs
    between runs, using each run's own condition.parquet threshold_{scope}
    joined via (poly_id, year)."""
    out: dict = {}
    for scope in ("local", "global"):
        thr_col = f"threshold_{scope}"
        dor_col = f"dor_{scope}"
        if (
            thr_col not in old_stands_all.columns
            or thr_col not in new_stands_all.columns
            or dor_col not in aligned_old_px.columns
            or dor_col not in aligned_new_px.columns
        ):
            out[scope] = None
            continue

        old_thr = old_stands_all[["poly_id", "year", thr_col]].drop_duplicates(subset=["poly_id", "year"])
        new_thr = new_stands_all[["poly_id", "year", thr_col]].drop_duplicates(subset=["poly_id", "year"])

        old_m = aligned_old_px[["poly_id", "year", dor_col]].merge(old_thr, on=["poly_id", "year"], how="left")
        new_m = aligned_new_px[["poly_id", "year", dor_col]].merge(new_thr, on=["poly_id", "year"], how="left")

        old_dor = old_m[dor_col].astype("float64").to_numpy()
        old_thr_v = old_m[thr_col].astype("float64").to_numpy()
        new_dor = new_m[dor_col].astype("float64").to_numpy()
        new_thr_v = new_m[thr_col].astype("float64").to_numpy()

        valid = ~np.isnan(old_dor) & ~np.isnan(old_thr_v) & ~np.isnan(new_dor) & ~np.isnan(new_thr_v)
        n_valid = int(valid.sum())
        if n_valid == 0:
            out[scope] = {"n_compared": 0, "n_differ": 0, "frac_differ": None, "frac_agree": None}
            continue

        old_poor = old_dor[valid] < old_thr_v[valid]
        new_poor = new_dor[valid] < new_thr_v[valid]
        n_differ = int(np.count_nonzero(old_poor != new_poor))
        out[scope] = {
            "n_compared": n_valid,
            "n_differ": n_differ,
            "frac_differ": n_differ / n_valid,
            "frac_agree": 1.0 - n_differ / n_valid,
        }
    return out


# ---------------------------------------------------------------------------
# stdout summary (item 5)
# ---------------------------------------------------------------------------

def print_summary(result: dict, args: argparse.Namespace) -> None:
    lines = []
    lines.append(f"compare_full_runs: OLD={args.old_dir}  NEW={args.new_dir}  raw={args.raw}")

    st = result["stands"]
    k = st["keys"]
    lines.append(
        f"[stands] old_rows={st['row_counts']['old']} new_rows={st['row_counts']['new']} "
        f"keys_identical={k['keys_identical']} fallback_used={k['fallback_dedup_join_used']} "
        f"old_dupe_rows={k['old_duplicate_rows']} new_dupe_rows={k['new_duplicate_rows']}"
    )
    non_id = [c for c, v in st["numeric_columns"].items() if not v["identical"]]
    lines.append(f"[stands] non-identical numeric cols ({len(non_id)}/{len(st['numeric_columns'])}): "
                  f"{', '.join(non_id) if non_id else 'none'}")
    for c in non_id:
        v = st["numeric_columns"][c]
        lines.append(
            f"    {c}: max|d|={fmt(v['max_abs_diff'])} mean|d|={fmt(v['mean_abs_diff'])} "
            f"p99|d|={fmt(v['p99_abs_diff'])} n_differ={v['n_rows_differing']} nan_mismatch={v['n_nan_pattern_mismatch']}"
        )

    for scope in ("local", "global"):
        ci = st["ci_analysis"].get(scope)
        if ci:
            lines.append(
                f"[stands] CI {scope}: width old_mean={fmt(ci['ci_width_old_mean'])} "
                f"new_mean={fmt(ci['ci_width_new_mean'])} "
                f"r(ci_lo)={fmt(ci['pearson_r']['ci_lo'])} r(ci_hi)={fmt(ci['pearson_r']['ci_hi'])} "
                f"max|d ci_lo|={fmt(ci['abs_diff_ci_lo']['max'])} max|d ci_hi|={fmt(ci['abs_diff_ci_hi']['max'])}"
            )

    if st.get("condition_analysis"):
        for scope in ("local", "global"):
            ca = st["condition_analysis"].get(scope)
            if ca:
                lines.append(
                    f"[stands] condition {scope}: class_changes={ca['n_class_changes']} "
                    f"good<->poor_flips={ca['n_good_poor_flips']} "
                    f"changes_by_ref_role={ca.get('changes_by_ref_role')}"
                )

    px = result["pixel_condition"]
    kp = px["keys"]
    lines.append(
        f"[pixel] old_rows={px['row_counts']['old']} new_rows={px['row_counts']['new']} "
        f"keys_identical={kp['keys_identical']} fallback_used={kp['fallback_dedup_join_used']} "
        f"old_dupe_rows={kp['old_duplicate_rows']} new_dupe_rows={kp['new_duplicate_rows']}"
    )
    non_id_px = [c for c, v in px["numeric_columns"].items() if not v["identical"]]
    lines.append(f"[pixel] non-identical numeric cols ({len(non_id_px)}/{len(px['numeric_columns'])}): "
                  f"{', '.join(non_id_px) if non_id_px else 'none'}")
    for c in non_id_px:
        v = px["numeric_columns"][c]
        lines.append(
            f"    {c}: max|d|={fmt(v['max_abs_diff'])} mean|d|={fmt(v['mean_abs_diff'])} "
            f"p99|d|={fmt(v['p99_abs_diff'])} n_differ={v['n_rows_differing']} nan_mismatch={v['n_nan_pattern_mismatch']}"
        )

    if result.get("frac_poor_agreement"):
        for scope in ("local", "global"):
            fp = result["frac_poor_agreement"].get(scope)
            if fp:
                lines.append(
                    f"[pixel] frac_poor agreement {scope}: n_compared={fp['n_compared']} "
                    f"n_differ={fp['n_differ']} frac_differ={fmt(fp['frac_differ'])}"
                )

    if result.get("threshold_json"):
        for scope in ("local", "global"):
            tj = result["threshold_json"].get(scope)
            if tj:
                lines.append(
                    f"[threshold] {scope}: old={fmt(tj['threshold_old'])} new={fmt(tj['threshold_new'])} "
                    f"diff={fmt(tj['threshold_diff'])} youden_j_diff={fmt(tj['youden_j_diff'])}"
                )

    print("\n".join(lines))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old-dir", required=True, help="Directory containing the old run's tables")
    p.add_argument("--new-dir", required=True, help="Directory containing the new run's tables")
    p.add_argument("--out", required=True, help="Path to write the JSON summary")
    p.add_argument("--raw", action="store_true", help="Compare raw loop checkpoint tables (stands/pix) instead of condition.parquet/pixel_condition.parquet")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    old_dir, new_dir = Path(args.old_dir), Path(args.new_dir)

    if args.raw:
        old_stands_path, old_pix_path = resolve_raw_files(old_dir)
        new_stands_path, new_pix_path = resolve_raw_files(new_dir)
        old_thresh_path = new_thresh_path = None
    else:
        old_stands_path, old_pix_path, old_thresh_path = resolve_full_files(old_dir)
        new_stands_path, new_pix_path, new_thresh_path = resolve_full_files(new_dir)

    result: dict = {
        "meta": {
            "old_dir": str(old_dir),
            "new_dir": str(new_dir),
            "raw_mode": bool(args.raw),
            "old_stands_file": str(old_stands_path),
            "new_stands_file": str(new_stands_path),
            "old_pixel_file": str(old_pix_path),
            "new_pixel_file": str(new_pix_path),
            "old_threshold_file": str(old_thresh_path) if old_thresh_path else None,
            "new_threshold_file": str(new_thresh_path) if new_thresh_path else None,
            "stand_key": STAND_KEY,
            "pixel_key": PIXEL_KEY,
            "note": "Key columns are excluded from the shared-numeric-column diff loop (they are always equal by construction once rows are aligned).",
        }
    }

    # ---------------- stands ----------------
    old_stands_all = pd.read_parquet(old_stands_path)
    new_stands_all = pd.read_parquet(new_stands_path)

    stands_numeric_cols = shared_numeric_columns(old_stands_path, new_stands_path, exclude=STAND_KEY)
    extra_cat_cols = [] if args.raw else ["condition_local", "condition_global", "ref_role"]
    stands_other_cols = list(dict.fromkeys(stands_numeric_cols + extra_cat_cols))

    aligned_old_st, aligned_new_st, stands_meta = build_comparable(
        old_stands_all, new_stands_all, STAND_KEY, stands_other_cols
    )

    stands_result: dict = {
        "row_counts": {"old": int(len(old_stands_all)), "new": int(len(new_stands_all))},
        "keys": stands_meta,
        "numeric_columns": {c: numeric_diff_stats(aligned_old_st[c], aligned_new_st[c]) for c in stands_numeric_cols},
        "ci_analysis": compute_ci_analysis(aligned_old_st, aligned_new_st),
    }
    stands_result["condition_analysis"] = None if args.raw else compute_condition_analysis(aligned_old_st, aligned_new_st)
    result["stands"] = stands_result

    # ---------------- pixels ----------------
    pixel_numeric_cols = shared_numeric_columns(old_pix_path, new_pix_path, exclude=PIXEL_KEY)
    old_pix_cols = pf_columns(old_pix_path)
    new_pix_cols = pf_columns(new_pix_path)
    read_cols = list(dict.fromkeys(PIXEL_KEY + pixel_numeric_cols))
    old_pix_all = pd.read_parquet(old_pix_path, columns=[c for c in read_cols if c in old_pix_cols])
    new_pix_all = pd.read_parquet(new_pix_path, columns=[c for c in read_cols if c in new_pix_cols])

    old_pix_rows = pf_rowcount(old_pix_path)
    new_pix_rows = pf_rowcount(new_pix_path)

    aligned_old_px, aligned_new_px, pix_meta = build_comparable(
        old_pix_all, new_pix_all, PIXEL_KEY, pixel_numeric_cols
    )

    pixel_result: dict = {
        "row_counts": {"old": int(old_pix_rows), "new": int(new_pix_rows)},
        "keys": pix_meta,
        "numeric_columns": {c: numeric_diff_stats(aligned_old_px[c], aligned_new_px[c]) for c in pixel_numeric_cols},
    }
    result["pixel_condition"] = pixel_result

    # ---------------- non-raw-only extras ----------------
    if args.raw:
        result["threshold_json"] = None
        result["frac_poor_agreement"] = None
    else:
        result["threshold_json"] = compare_threshold_json(old_thresh_path, new_thresh_path)
        result["frac_poor_agreement"] = compute_frac_poor_agreement(
            aligned_old_px, aligned_new_px, old_stands_all, new_stands_all
        )

    result = sanitize(result)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print_summary(result, args)
    print(f"\nWrote JSON summary to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
