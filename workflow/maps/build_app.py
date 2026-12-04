"""Builds the Earth Engine explorer app results/map_layers/gee_load.js.

Inserts the region statistics (results/map_layers/app_stats.json, from maps/app_stats.py) into the app template
maps/gee_app_template.js at its single __STATS_JSON__ placeholder. Paste the output into the Code Editor and publish
it as an EE App; the RECOVER assets must be readable by the app ("Anyone can read").

Inputs: workflow/maps/gee_app_template.js, results/map_layers/app_stats.json
Output: results/map_layers/gee_load.js
Run: pixi run python workflow/maps/app_stats.py && pixi run python workflow/maps/build_app.py
"""
import json
from pathlib import Path

import paths

SRC = Path(__file__).with_name("gee_app_template.js")
STATS = paths.RESULTS / "map_layers" / "app_stats.json"
OUT = paths.RESULTS / "map_layers" / "gee_load.js"
HEADER = ("// RECOVER old-field condition explorer (Earth Engine App). Built by workflow/maps/build_app.py from\n"
          "// workflow/maps/gee_app_template.js and results/map_layers/app_stats.json: edit those, not this file.\n"
          "// The assets must be readable by the app (share 'Anyone can read'). Publish: Apps > New App.\n")


def main():
    js = SRC.read_text(encoding="utf-8")
    assert js.count("__STATS_JSON__") == 1, "template must hold one __STATS_JSON__ placeholder"
    stats = json.dumps(json.loads(STATS.read_text(encoding="utf-8")), separators=(",", ":"))
    OUT.write_text(HEADER + js.replace("__STATS_JSON__", stats), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.1f} kB)")


if __name__ == "__main__":
    main()
