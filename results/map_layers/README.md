# Final 2022 condition and trajectory layers (South Africa, abandoned cropland)

Written by `workflow/maps/export_layers.py` (scoring configuration `v3_k25`, reported scope `bio`).
Cloud-Optimised GeoTIFFs, EPSG:4326, 0.000269493 deg (~30 m), grid of `trajectory_classification_30m.tif`, ZSTD + predictor, 512 x 512 tiles, internal overviews.

Pixels: abandoned 30 m pixels (secondary natural since 1990) with SANLC 2022 class 1 or 2 and a GPP/SVH trajectory, i.e. the domain of the manuscript's condition and trajectory numbers. Condition bands are nodata in the bioregions that are not reported (5, 17, 18, 32, 33, 38, 65) and where no class could be fitted. Trajectory bands cover the whole domain.

Decode: real value = stored value x scale (offset 0). The band scales are stored in the GeoTIFF metadata. QGIS and R (terra) apply them on load, so do not multiply again; rasterio returns the stored integers (mask nodata, then multiply by src.scales); Earth Engine ignores them, so `gee_snippet.js` and the explorer app `gee_load.js` apply them.

## condition_2022.tif

uint16, nodata 65535, 35,733,577 pixels with data, 403.0 MB. Earth Engine pyramiding policy: **MEAN**.

| band | name | scale | meaning |
|---|---|---|---|
| b1 | dor | 0.0001 | Degree of regeneration (DoR) 2022, bioregion scope, 0-1 |
| b2 | dor_lo | 0.0001 | Lower bound of the 95% DoR interval (reference-pool bootstrap) |
| b3 | dor_hi | 0.0001 | Upper bound of the 95% DoR interval (reference-pool bootstrap) |
| b4 | dor_threshold | 0.0001 | Bioregion DoR threshold (Youden's J, stable naturals vs converted land) |
| b5 | condition_index | 0.0001 | Auxiliary: DoR rescaled to 0-1 with one national monotone spline; not used in the article (use dor and condition_class) |

## classes_2022.tif

uint8, nodata 0, 35,822,331 pixels with data, 50.5 MB. Earth Engine pyramiding policy: **MODE**.

| band | name | scale | meaning |
|---|---|---|---|
| b1 | condition_class | 1 | Condition class: 1 near-natural (interval above threshold), 2 indeterminate (interval contains threshold), 3 severely degraded (interval below threshold) |
| b2 | trajectory_group | 1 | Trajectory group 2000-2022: 1 both up, 2 GPP only, 3 height only, 4 invaded candidate (positive trend on a NIAPS pixel), 5 stable, 6 degrading |
| b3 | traj_class | 1 | GPP/SVH trajectory class: 1 GPP and SVH both increasing; 2 GPP increasing, SVH no trend; 3 SVH increasing, GPP no trend; 4 no trend in either; 5 GPP decreasing; 6 SVH decreasing; 7 both decreasing (Mann-Kendall p < 0.05 with Theil-Sen sign, 2000-2022; decreasing overrides increasing) |

## trends_2000_2022.tif

int16, nodata -32768, 35,822,331 pixels with data, 411.0 MB. Earth Engine pyramiding policy: **MEAN**.

| band | name | scale | meaning |
|---|---|---|---|
| b1 | gpp_slope | 0.01 | Theil-Sen slope of annual GPP 2000-2022 (GPP units per year) |
| b2 | svh_slope | 0.001 | Theil-Sen slope of annual short-vegetation height 2000-2022 (m per year) |
| b3 | gpp_p | 0.0001 | Two-sided Mann-Kendall p of annual GPP 2000-2022 |
| b4 | svh_p | 0.0001 | Two-sided Mann-Kendall p of annual SVH 2000-2022 |

## Upload to Earth Engine

1. Code Editor > Assets > NEW > Image upload (GeoTIFF). Select one file per asset.
2. Asset ID, e.g. `projects/<your-project>/assets/recover/condition_2022`.
3. Advanced options: set the pyramiding policy given above (MODE for `classes_2022`, MEAN for the others) and leave the no-data value to the file's own (or set it to the value above).
4. Earth Engine names the bands b1, b2, ...; `gee_snippet.js` renames and scales them.

Command line alternative (files must be in Cloud Storage first):

```
earthengine upload image --asset_id=projects/<p>/assets/recover/classes_2022 \
  --pyramiding_policy=MODE --nodata_value=0 gs://<bucket>/classes_2022.tif
```

Check: class shares recomputed from `classes_2022` match `results/headline_numbers.json` (largest difference 0.0000).

Licence: the layers are released under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/; `LICENSE-LAYERS` in the repository root). Credit the authors and cite the article.

Positive-trend land, as the manuscript reports it, is `trajectory_group` 1-3 on pixels with NIAPS = 0. Groups 1-3 also hold 5,540 pixels outside the NIAPS raster (NIAPS = -1), which the manuscript's positive-trend total leaves out.
