"""UTM labels -> EPSG, and the two places a wrong hemisphere used to hide."""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from condition.blocks import edge_distance
from condition.crs import utm_epsg


@pytest.mark.parametrize("zone,epsg", [("32N", 32632), ("35S", 32735), ("1N", 32601),
                                       ("60S", 32760), (" 33s ", 32733)])
def test_utm_epsg_reads_both_hemispheres(zone, epsg):
    assert utm_epsg(zone) == epsg


@pytest.mark.parametrize("bad", ["35", "61N", "0S", "35X", "", "EPSG:32735"])
def test_utm_epsg_refuses_what_it_cannot_read(bad):
    with pytest.raises(ValueError):
        utm_epsg(bad)


def test_edge_distance_in_the_southern_hemisphere():
    """A pixel 15 m inside a 90 m square in UTM 35S is 15 m from the edge.

    Read as 35N, the same pixel moved ~10,000 km and every edge distance came
    out near 1e7 m, so no pixel was ever an edge pixel.
    """
    x0, y0 = 600_000.0, 6_400_000.0
    square = shapely.box(x0, y0, x0 + 90, y0 + 90)
    poly = gpd.GeoDataFrame({"poly_id": ["A"]}, geometry=[square], crs="EPSG:32735")
    sites = pd.DataFrame({"pixel_id": [0, 1], "utm_zone": ["35S", "35S"],
                          "x": [x0 + 15, x0 + 45], "y": [y0 + 45, y0 + 45]})
    mem = pd.DataFrame({"pixel_id": [0, 1], "poly_id": ["A", "A"]})
    d = edge_distance(mem, sites, poly, working_crs=32735).to_numpy()
    np.testing.assert_allclose(d, [15.0, 45.0], atol=1e-6)
