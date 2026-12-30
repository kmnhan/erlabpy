# Workspaces from released versions

Each archive contains one Manager workspace saved with the indicated release.
The inputs are small synthetic arrays. [The tests](../test_released.py) unpack
a private copy and use the current reader. Keep the original files unchanged.
To reproduce a case, use the corresponding release, save with the Manager,
then compress the file with `gzip -n -9`. Window IDs, timestamps and HDF5
layout can differ between runs.

Use the name `scan` and coordinates that start at zero and increase by one
unless specified below. Hide the windows before saving, except for MeshTool.

## [v3.27.3](https://github.com/kmnhan/erlabpy/tree/868c4f68e2599ee4cba34fc37d59449e8eda83f8) (schema 6)

- **missing-shift**. Create `np.arange(15.).reshape(3, 5)` on `(x, eV)` with
  energies from −2 to 2. Open `edge = [0., 1., -1.]` along `x`. Shift the
  scan along `eV` with this ImageTool and the default sign. Open the result
  in a separate top-level window. Remove the edge before saving. The
  workspace retains the reference to the edge without its values.

## [v3.29.1](https://github.com/kmnhan/erlabpy/tree/97a992f38d3da82f6e209faea4b605e77eed97ff) (schema 7)

- **slice**. Save `np.arange(120, dtype=np.float32).reshape(3, 5, 8)` on
  `(z, x, y)` with `z = [3., 4., 5.]` and `units="counts"` as `scan-329.h5`.
  Open the relative path through the Manager with `xr.load_dataarray` and
  `engine="h5netcdf"`. Add `scan.isel(z=1)` as a child with Auto off.
  The test supplies the missing file only after reopening the workspace.

## [v3.30.1](https://github.com/kmnhan/erlabpy/tree/dde71605a2ceea84b85d63781606a5f5dbc5c23f) (schema 7)

- **console**. Open `np.arange(189.).reshape(9, 21)` with
  `alpha = np.linspace(-1, 1, 9)` and `eV = np.linspace(-0.1, 0.1, 21)`.
  Run `tools.itool(tools[0] * 2, manager=True, execute=False)` in the
  Manager console and save both windows.
- **console-derivative**. Double `np.arange(120.).reshape(10, 12) + 20`
  on `(x, y)` with the same console command. Open dtool from the image
  of the doubled scan and open its result in ImageTool.
- **console-images**. Open `input-1.nc` and `input-5.nc` by their relative
  paths with `xr.load_dataarray` and `engine="h5netcdf"`. Each file contains
  `np.arange(20, dtype=np.float32).reshape(4, 5)` plus the number in its
  name on (x, y). Use the console to open the difference, then
  `tools[0] > 2`, `tools[3] + tools[3]`, `tools[0].astype("int16")` and
  `tools[5] * 5000` as separate results.
- **console-concat** and **concat-console**. Open the same scan and
  a second scan with 100 added. Double the first scan in the console
  and concatenate the original two windows with the default settings.
  Reverse the order of these two actions for **concat-console**.
- **interpolate-concat**. Use the same two scans and a third scan
  with `x = np.arange(8.) + 0.5` and the same `y` coordinates. Interpolate
  the first scan onto the third, then concatenate the first two scans.
- **denoise**. Run DenoiseTool on `np.arange(30.).reshape(5, 6) ** 2`
  named `spectrum` on `(beta, eV)`. Use the bundled CPU model with one
  thread, resize to 8 energy and 10 angle points, and turn off test time
  augmentation. Save before opening the result in ImageTool.
- **derivative**. With `x = np.arange(6.)`, open
  `(x[:, None] + 2 * x[None, :]) ** 3` on `(alpha, eV)` in DerivativeTool.
  Open the result in ImageTool and hide all three windows before saving.
- **filtered-selection**. Open `np.arange(144.).reshape(6, 8, 3)**2 + 20`
  on `(alpha, eV, beta)`. Open the main image at `beta=1` in a new
  window, turn off Auto and apply a three-point boxcar along `eV` to
  the slice.
- **duplicate**. Start with `np.arange(24, dtype=np.float32).reshape(2, 3, 4)`
  on `(z, x, y)` with `z = [10., 11.]`. Add `scan.isel(z=1)` as a child
  with Auto off. Replace the scan with `scan + 1`, refresh the child, then
  duplicate the parent. Interpolate the second slice onto the first slice's
  grid in a separate window. Both input records use the same revision ID.
- **kspace**. Open `generate_data_angles(shape=(6, 7, 5), noise=False,
  assign_attributes=True)` in KspaceTool. Save before opening the
  converted data in ImageTool.
- **missing-input**. Interpolate `np.arange(12.).reshape(3, 4)` on `(x, y)`
  onto a window named `grid` with zeros at `x = [0.5, 1.5]` and
  `y = [0.5, 1.5, 2.5]`. Use linear interpolation on both axes. Open the
  result in a separate top-level window and remove the grid. The workspace
  retains a checkpoint of the grid.
- **tool-output**. With `x = np.arange(16)`, open
  `(1. + x[:, None]) * np.tile([2., 1., 0.5, 1.], 4)` on `(alpha, eV)`.
  Run MeshTool with peaks `(8, 8)`, `(8, 12)`, `(8, 4)`, order 1, no padding,
  ROI half-width 1, `k=0.5`, feather 0, no edge correction and the constant
  method. Open the corrected scan and the mesh. Change feather to 1 and
  save without running the calculation again. The two output windows
  retain the earlier values. The editor retains the new settings.
