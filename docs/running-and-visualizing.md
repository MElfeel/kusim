# Running a kusim case and looking at the results

This page takes you from a model file to pictures, and says what each kind of picture needs installed.
If you have not installed kusim yet, do [`readme.md`](../readme.md) (Install) or the
[beginner setup guide](setup-for-beginners.md) first.

Commands are written as `kusim ...` and `python ...`. Put `uv run` in front of them (or activate `.venv` once per
terminal), and if `kusim` is not found write `python -m kusim ...`, which is the same program (on Windows with the
Python launcher: `py -m kusim ...`).

## 1. What you need

| I want to... | It needs | How to set it up |
|---|---|---|
| **run** a case, read the results as tables | the core install (NumPy, SciPy, pandas, matplotlib) | `uv sync` |
| draw **maps, cross-sections, 3-D blocks, well plots** and save **GIF movies** (`kusim.viz`) | matplotlib only (Pillow, which writes the GIFs, comes with it) | nothing more |
| the **interactive 3-D view** with a time slider (`viz.interactive_3d`, `.html` files) | the `plotly` package | `uv sync --extra viz` (also included in `--extra dev`) |
| **figures from JSON** with `kusim plot` as **`.html` or `.json`** | `plotly` | `uv sync --extra plot` |
| the same figures as **`.png`, `.svg`, `.pdf`** | `plotly` + `kaleido` **and a Chrome or Chromium browser** on the machine | `uv sync --extra plot`, then install Chrome/Chromium if you have none |
| open the results in **ParaView** | the free ParaView application (not a Python package) | section 5 |
| work in **notebooks** | JupyterLab | `uv run --with jupyterlab jupyter lab` |

You do **not** need a VTK package for ParaView (kusim writes the files itself), nor Fortran, nor a Windows-only tool.
Python 3.10 or newer is required; `uv` installs 3.12 for you.

Quick check that the optional pieces are there:

```
uv run kusim version
uv run python -c "import plotly; print('plotly', plotly.__version__)"     # only for the interactive view
```

## 2. Run a case

**From the command line** (a model is a JSON file; see [`json-format.md`](json-format.md)):

```
kusim template -o model.json                 # a small layered waterflood: 10 x 10 x 3 blocks, one injector, one producer
kusim validate model.json                    # checks the model without running it
kusim run model.json --out results --fields all --save-every 20
```

`results/summary.json` says whether the run was healthy and gives the final rates and volumes of each well;
`results/results.json` holds the well tables and the maps. **`--fields all` (with `--save-every N`, here every 20 steps)
is what makes movies and time sliders possible.** The default is `--fields last`: only the final maps are stored, so you
get one frame. Add `--csv` to also write `wells.csv`, `perforations.csv`, `pressure.csv` and `sw.csv`.

**From Python** (the same model, nothing saved to disk unless you ask):

```python
import kusim

model = kusim.load_model("model.json")             # or build one: see examples/tutorial_first_simulation.ipynb
results = kusim.Simulator(model, save_every=20).run()
```

To look at a run that the command line wrote: `results = kusim.Results.from_json("results/results.json")`.

## 3. Read the results

```python
p1 = results.well("P1")                     # pandas table: one row per time step
print(p1[["time", "oil_rate", "water_rate", "water_cut", "cum_oil"]].tail())

results.perforations_of("P1")               # one row per perforation per step (the layers of a multi-layer well)
results.sw_3d(-1)                           # water saturation at the last snapshot, shape (layers, rows, columns)
results.times, results.sw, results.pressure # snapshot times (days) and the flat maps, one row per snapshot
```

Units are oilfield units; rates are STB/day, positive for producers and injectors alike
([`units-and-assumptions.md`](units-and-assumptions.md)).

## 4. Look at the results

All of these take the `Results` object and draw on one colour scale for the whole run, so frames can be compared.

```python
from kusim import viz

viz.plot_wells(results)                      # rates, bottom-hole pressures, water cut, cumulative volumes
viz.plot_layers(results, "sw")               # map of every layer side by side ("pressure" works too)
viz.plot_cross_section(results, "sw", plane="xz", index=1, vertical_exaggeration=4)   # vertical slice
viz.plot_inflow_profile(results, "P1")       # how a multi-layer well draws from each layer
viz.plot_perforation_rates(results, "P1")    # the same through time
viz.plot_voxels(results, "sw", cutaway=True) # 3-D blocks; cutaway removes one corner to show the inside
viz.animate_layer(results, "layer3.gif", layer=3)         # a GIF of one layer
viz.interactive_3d(results, cutaway=True).show()          # Plotly, rotate with the mouse, time slider
viz.export_vtk(results, "paraview")          # files for ParaView (section 5)
```

| Question | Use |
|---|---|
| How did the wells perform? | `plot_wells` |
| Where is the water, layer by layer? | `plot_layers` |
| What does it look like in depth, and where are the perforations? | `plot_cross_section` |
| What is the overall 3-D shape? | `plot_voxels` (cut-away), `interactive_3d`, ParaView |
| How does it change in time? | `animate_layer`, `animate_voxels`, the Plotly slider, ParaView's Play button |

Practical notes:

- In a **script**, call `plt.show()` to open windows, or `fig.savefig("name.png")` to write a file (on a machine
  without a display, put `import matplotlib; matplotlib.use("Agg")` first). In a **notebook**, write
  `fig = viz.plot_layers(results)` (not a bare call) so each picture is drawn once.
- `interactive_3d(...)` returns a Plotly figure: `.show()` opens a browser tab, `viz.save_html(fig, "model.html")` writes a
  file you can send, and in JupyterLab the figure can be displayed by ending a cell with its name. The interactive HTML
  has been exported to images in tests but has not been tried in every browser; if it does not appear, the static
  pictures carry the same information.
- **All viewers at once:** `python examples/03_visualization.py` (about 25 s) runs a layered model and writes every
  picture, both GIFs, the HTML and the ParaView folder into `examples/output/`. Its first lines list the files.
- **Any model, one command:** `python examples/demo_viewers.py MODEL.json --time 250` runs any model file and writes every
  viewer that makes sense for its shape (wells, layer maps, cross-sections, 3-D blocks with a cut-away, per-layer inflow,
  a GIF, the interactive HTML and the ParaView folder) into `demo_output/`. `--time` is the day shown in the still
  pictures (pick a moment when the front is inside the model), `--exaggeration` stretches the vertical axis.
  To use a model built in Python, save it first: `model.to_json("my_model.json")`.
- **Step-by-step tutorial with all the plots:** `examples/tutorial_first_simulation.ipynb`
  (`uv run --with jupyterlab jupyter lab examples/tutorial_first_simulation.ipynb`).
- **From the command line only** (no Python): `kusim tables`, `kusim plot-template`, `kusim plot` draw Plotly figures from
  a JSON description: see [`plotting.md`](plotting.md). 3-D and animation are not covered there.

## 5. ParaView (optional)

ParaView is a free, separate application for 3-D scientific data. Use it when you want to rotate and slice a large model,
or look at pressure and saturation together, more comfortably than the matplotlib or Plotly views allow. You do not need it
for the course.

**Install it (once).** Download the installer for your system (Windows, macOS or Linux) from <https://www.paraview.org/download/> and
run it. Nothing needs to be added to Python. (The export was checked with
ParaView 6.2.0.)

**Export the run.** You need a run with several snapshots (section 2: `save_every`, or `--fields all` on the command
line):

```python
viz.export_vtk(results, "paraview")          # writes paraview/kusim.pvd, kusim_0000.vtu, kusim_0001.vtu, ... and kusim_wells.vtp
```

**Open it in ParaView.**

1. *File > Open* and choose **`kusim.pvd`** (the file that lists all times; do not open the `.vtu` files one by one),
   then click **Apply**.
2. In the colour menu of the toolbar choose **`sw`** (water saturation) or **`pressure`**. The cell arrays are
   `pressure`, `sw`, `so` and the block indices `block`, `i`, `j`, `k` (the layer is `k`, 1 = top).
3. Press **Play** in the time controls to see the time-lapse.
4. To see the wells, open **`kusim_wells.vtp`** as well and click Apply; apply a **Tube** filter to make the wellbores
   thick.

Notes: depth is written as elevation (z = -depth), so the model is the right way up. Layers are thin compared with the
model, so a *Transform* filter that scales Z by 3 to 5 usually makes the picture easier to read. If the colours look
uniform, click *Rescale to data range* (or *to custom range*, for example 0.2 to 0.8 for `sw`).

Checked with ParaView 6.2.0: a run saved every 50 days loads as 21 time steps of 300 cells with the arrays above, and the
wells file loads as well. (Checked by loading the files with ParaView's own Python, `pvpython`; the clicks above are
standard ParaView and were not recorded here.)

## 6. When something does not work

| Symptom | Cause and fix |
|---|---|
| `ImportError: interactive plots need plotly` | `uv sync --extra viz` (or `pip install plotly`) |
| `kusim plot` to `.png` fails | images need `kaleido` **and a Chrome or Chromium browser**; install both, or write `.html` / `.json`, which need no browser |
| `kusim: command not found` | the environment is not active: use `uv run kusim ...` or `python -m kusim ...` |
| A movie or the time slider shows only one frame | the run stored one snapshot: run with `--fields all --save-every N` (command line) or `save_every=N` (Python) |
| Every picture appears twice in a notebook | write `fig = viz.plot_layers(...)` instead of a bare call |
| `plt.show()` opens nothing on a server | use `matplotlib.use("Agg")` and `fig.savefig(...)` |
| ParaView opens but shows nothing | open `kusim.pvd`, click **Apply**, and pick `sw` or `pressure` in the colour menu |
| ParaView shows the reservoir but no wells | open `kusim_wells.vtp` separately and click Apply |
| A saturation map looks all one colour | the field has not changed yet (early frame), or the colour range is wrong: use the same limits for all frames |
| The run is refused as too big | `kusim run` limits (`--max-cells`, `--max-seconds`, `--max-output-mb`); see [`json-format.md`](json-format.md) |

## 7. Where next

| I want to... | Go to |
|---|---|
| learn by building a model, with every plot | `examples/tutorial_first_simulation.ipynb` |
| see what each viewer produces | `python examples/03_visualization.py`, then `examples/output/` |
| understand 3-D layered results and multi-layer wells | `course/day19/day19_layered_models_and_visualisation.ipynb` |
| every command and the model format | [`json-format.md`](json-format.md) |
| units and what the model assumes | [`units-and-assumptions.md`](units-and-assumptions.md) |
