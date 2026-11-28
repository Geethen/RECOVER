"""UTM zone labels -> EPSG codes, in one place.

AlphaEarth stores every pixel in its own UTM zone, and the pipeline carries
that zone as a label such as ``"32N"`` or ``"35S"``. The two hemispheres are
different coordinate systems: WGS84 / UTM north is EPSG:326xx with northings
measured from the equator, south is EPSG:327xx with a 10,000 km false
northing. Reading a southern label as northern raises no error -- it moves
every point about 10,000 km north, so an Eastern Cape pixel at 32 S lands in
Russia at 58 N.

That is exactly what the copy of this conversion that had been written out
inline as ``32600 + int(zone[:-1])`` did in four places, written for the
Norway deployment where every zone is northern: edge distances came out at
~9,999 km (so no pixel was ever an edge pixel), the GeoTIFFs and the
GeoPackage pixel layer were georeferenced in the wrong hemisphere, and the
Hansen sampler would have queried the wrong continent. Every caller now goes
through `utm_epsg`, which refuses a label it cannot read rather than
guessing.
"""
from __future__ import annotations

import re

__all__ = ["utm_epsg"]

_ZONE = re.compile(r"^\s*(\d{1,2})\s*([NnSs])\s*$")


def utm_epsg(zone: str) -> int:
    """``"32N"`` -> 32632, ``"35S"`` -> 32735 (WGS84 / UTM)."""
    m = _ZONE.match(str(zone))
    if not m or not 1 <= int(m.group(1)) <= 60:
        raise ValueError(f"not a UTM zone label: {zone!r} (expected e.g. '35S')")
    return (32600 if m.group(2).upper() == "N" else 32700) + int(m.group(1))
