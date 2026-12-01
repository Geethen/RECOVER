"""Second round of re-extraction: 50 km cells that the first extraction left empty or less than 60% full.

A count of the old-field mask per 50 km coveringGrid cell (asset `RECOVER/abandoned_ag` == 10, 30 m), compared with
the extracted pixels, found 42 cells with no pixels (Limpopo: Central Bushveld, Lowveld and Mopane; the former
Transkei) and 18 cells with less than 60% of the mask pixels. Elsewhere the ratio of extracted to mask pixels is
about 1.1, because the 3 x 3 closing adds pixels. Together the gaps hold about 0.55 Mha of mask pixels. The first
round (workflow/inputs/oldfield_refill_tiles.py) had recovered 7 cells. This script uses the same stack and
sub-rectangle sampling; partial cells are re-extracted whole, and
workflow/inputs/oldfield_refill_merge_round2.py drops the pixels that already exist.

Inputs:  Earth Engine layers (as workflow/inputs/oldfield_refill_tiles.py)
Outputs: data/external/abandoned_fill2/<ix>_<iy>_<k>.parquet
Run:     pixi run -e gee python workflow/inputs/oldfield_refill_tiles_round2.py
"""
import paths
from pathlib import Path

f19 = paths.load_script("inputs/oldfield_refill_tiles.py", "f19")

f19.OUT = paths.EXTERNAL / "abandoned_fill2"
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
