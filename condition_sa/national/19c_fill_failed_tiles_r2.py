"""Second round of re-extraction (2026-10-25): 50 km cells that the original extraction left empty or < 60% full.

The user saw gaps on the Fig. 2 density map (north-east and east coast). A count of the abandoned-land mask per
50 km coveringGrid cell (asset `RECOVER/abandoned_ag` == 10, 30 m) against the extracted pixels found 42 cells with
no pixels (Limpopo: Central Bushveld, Lowveld, Mopane; the former Transkei) and 18 with < 60% of the mask pixels
(elsewhere the extracted/mask ratio is ~1.1, the 3x3 closing adds pixels) -- c. 0.55 Mha of mask pixels. Round 1
(19_fill_failed_tiles.py, 2026-10-18) had recovered 7 cells. Same stack and sub-rectangle sampling as 19_; partial
cells are re-extracted whole and 20c_ drops the pixels that already exist.
Output: code/data/abandoned_fill2/<ix>_<iy>_<k>.parquet. Run: pixi run -e gee python national/19c_fill_failed_tiles_r2.py
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("f19", HERE / "19_fill_failed_tiles.py")
f19 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(f19)

f19.OUT = HERE.parents[1] / "data" / "abandoned_fill2"
f19.CELLS = [(60, -54), (60, -53), (61, -54), (61, -53), (61, -52), (62, -54), (62, -53), (62, -52), (62, -51),
             (63, -54), (63, -53), (63, -52), (63, -51), (64, -53), (64, -51), (64, -50), (65, -70), (65, -54),
             (65, -53), (65, -51), (65, -50), (66, -70), (66, -69), (66, -54), (66, -53), (66, -51), (66, -50),
             (67, -69), (67, -68), (67, -53), (67, -52), (67, -51), (67, -50), (68, -54), (68, -53), (68, -52),
             (68, -51), (68, -50), (69, -54), (69, -53), (69, -50), (70, -55),
             # partial (< 60% of the mask pixels extracted)
             (64, -54), (66, -52), (65, -52), (64, -52), (65, -55), (68, -61), (66, -55), (67, -54), (62, -70),
             (68, -60), (67, -55), (68, -55), (72, -62), (68, -59), (47, -69), (58, -76), (54, -75), (69, -55)]

if __name__ == "__main__":
    f19.main()
