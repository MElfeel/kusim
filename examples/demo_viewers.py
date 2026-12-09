"""Demo: run ANY kusim model file and write every viewer for it.

    python examples/demo_viewers.py MODEL.json [--time DAY] [--out FOLDER] [--exaggeration N]

MODEL.json is any model in kusim's JSON format: the output of ``kusim template``, ``kusim convert``,
``kusim import-deck``, or ``model.to_json("name.json")`` from Python.  The script runs it, then writes
into FOLDER (default ``demo_output``):

    wells.png                    rates, bottom-hole pressures, water cut, cumulative volumes
    layers_sw.png                map of every layer (only if the model has more than one row)
    section_sw.png               vertical cross-section of the water saturation at --time
    section_pressure.png         the same for pressure
    voxels_sw.png                the 3-D blocks (with a cut-away if the model is 3-D)
    inflow_<well>.png            how each multi-layer well draws from its layers
    movie.gif                    time-lapse
    model_sw.html                interactive 3-D view with a time slider (needs plotly)
    paraview/kusim.pvd           open this in ParaView

--time is the day to show in the still pictures (default: a third of the run): pick a moment when the
front is INSIDE the model; at the end of a long run everything may be flooded and the pictures uniform.
--exaggeration stretches the vertical axis (default: chosen from the shape of the grid).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # write files, open no windows

import kusim
from kusim import Simulator, viz


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", help="model JSON file")
    ap.add_argument("--time", type=float, default=None, help="day shown in the still pictures")
    ap.add_argument("--out", default="demo_output", help="output folder")
    ap.add_argument("--exaggeration", type=float, default=None, help="vertical exaggeration")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = kusim.load_model(args.model)
    g = model.grid
    n_steps = int(round(model.t_end / model.dt))
    save_every = max(1, n_steps // 60)                       # about 60 snapshots, enough for a movie
    print(f"{g.nx} x {g.ny} x {g.nz} blocks, {n_steps} steps of {model.dt:g} days; keeping a snapshot every {save_every} steps")

    results = Simulator(model, save_every=save_every).run()
    t_show = args.time if args.time is not None else results.times[-1] / 3.0
    height = float(g.z_edges[-1] - g.z_edges[0])
    extent = float(max(g.x_edges[-1], g.y_edges[-1]))
    ve = args.exaggeration or float(min(10, max(1, round(0.25 * extent / height))))
    print(f"{len(results.times)} snapshots up to day {results.times[-1]:g}; still pictures at day {t_show:g} "
          f"(nearest snapshot); vertical exaggeration {ve:g}")

    written = []

    def save(fig, name):
        fig.savefig(out / name, dpi=110, bbox_inches="tight")
        written.append(name)

    save(viz.plot_wells(results), "wells.png")
    if g.ny > 1:                                              # a map needs more than one row
        save(viz.plot_layers(results, "sw", time=t_show), "layers_sw.png")
    save(viz.plot_cross_section(results, "sw", plane="xz", index=1, time=t_show, vertical_exaggeration=ve), "section_sw.png")
    save(viz.plot_cross_section(results, "pressure", plane="xz", index=1, time=t_show, vertical_exaggeration=ve), "section_pressure.png")
    save(viz.plot_voxels(results, "sw", time=t_show, cutaway=(g.nx > 1 and g.ny > 1), vertical_exaggeration=ve), "voxels_sw.png")
    for name, blocks in results.completions.items():
        if len(blocks) > 1:                                   # only a multi-layer well has a profile to show
            save(viz.plot_inflow_profile(results, name, time=t_show), f"inflow_{name}.png")

    if g.ny > 1:
        viz.animate_layer(results, out / "movie.gif", layer=1, max_frames=30)
    else:                                                     # a 1-D or 2-D slice: animate the 3-D blocks instead
        viz.animate_voxels(results, out / "movie.gif", max_frames=30, vertical_exaggeration=ve)
    written.append("movie.gif")

    try:
        viz.save_html(viz.interactive_3d(results, max_frames=30, vertical_exaggeration=ve), out / "model_sw.html")
        written.append("model_sw.html")
    except ImportError:
        print("(no interactive view: install plotly with  uv sync --extra viz)")

    pvd = viz.export_vtk(results, out / "paraview", max_frames=30)
    written.append(str(Path("paraview") / pvd.name))

    print(f"\nwritten to {out.resolve()}:")
    for name in written:
        print("  ", name)
    print("\nParaView: File > Open paraview/kusim.pvd, Apply, colour by 'sw', press Play.")


if __name__ == "__main__":
    main()
