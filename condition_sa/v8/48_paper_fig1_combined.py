"""Fig. 1, combined option (user to choose, 2026-10-18): (a) workflow schematic over (b) extent map and (c) area
per biome. The separate options are fig1a_workflow (46_) and fig1_extent (44_).
Run: pixi run python v8/48_paper_fig1_combined.py
"""
import importlib.util

import lib


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, lib.HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


pf = _load("pf", "44_paper_figures.py")
wf = _load("wf", "46_paper_workflow.py")


def main():
    d = pf.load()
    fig = pf.plt.figure(figsize=(183 * pf.MM, 140 * pf.MM))
    top = fig.add_axes([0.0, 0.6, 1.0, 0.39])
    wf.draw(top)
    pf.letter(top, "a", 0.012, 0.95)
    pf.fig1_panels(fig, fig.add_axes([0.0, 0.01, 0.58, 0.56]), fig.add_axes([0.72, 0.1, 0.25, 0.43]), d,
                   pf.basemap(), letters="bc")
    pf.save(fig, "fig1_combined")


if __name__ == "__main__":
    main()
