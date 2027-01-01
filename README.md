# flowforms

![Python · VTK](https://img.shields.io/badge/Python-VTK-365987?style=flat-square)

Read a single simulation frame or a time series from VTK and PVD files. The same `Frame` and `Series` interfaces accept periodic grids from [vonkarman](https://github.com/alejandro-soto-franco/vonkarman) and triangulated surfaces from [Cartan](https://github.com/alejandro-soto-franco/cartan).

<img src="docs/readme/example.png" alt="Energy decays exponentially and enstrophy oscillates between 1 and 1.5 over 50 samples." width="610">

The [plotting test](tests/test_figures_plots.py) constructs 50 synthetic samples between $t=0$ and $t=5$. Both series are dimensionless. [Figure source](docs/readme/example.tex)

## Status

The package includes snapshot and time-series readers. The [figure tests](tests/test_figures_plots.py) exercise the decay and spectrum plots and check PNG, PDF and SVG export.

## Install

```bash
uv sync
```

## Usage

```python
import flowforms.io as fio

# A single snapshot (.vti grid, or .vtu/.vtp mesh)
frame = fio.load("snapshot.vti")
print(frame.kind)            # "grid" | "surface" | "volume-mesh"
print(frame.fields())        # available point/cell arrays
speed = frame.derive("velocity_mag").array("velocity_mag")

# A time series (.pvd collection)
series = fio.load_series("run.pvd")
for f in series:             # iterates in simulation-time order
    ...
```

## Interchange conventions

- Grid point data: `velocity`, `vorticity` (3-component), `omega_mag` (scalar).
- Derived fields: `velocity_mag`, `vorticity`, `qcriterion`, `omega_mag`.
- Headless nematic directors are emitted with a `__nematic` name suffix so the
  renderer can draw them double-ended.

## License

MIT
