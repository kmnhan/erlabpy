(how-to-gui-manager-extensions)=

# Manager extensions

Suppose you often smooth a noisy cut to locate a weak band. You want to
average along the energy axis and leave the momentum axis untouched.
A short Python function can do this in the notebook and appear in the
Manager's {guilabel}`Extensions` menu.

## Trying the calculation on one cut

Save the function below as `energy_tools.py`. It uses
{func}`erlab.analysis.image.gaussian_filter` on a uniformly spaced `eV`
axis. The width is the standard deviation of the Gaussian in meV.
The function converts it to the coordinate unit, eV.

```python
import xarray as xr

import erlab.analysis as era
from erlab.extensions import routine


@routine(name="Smooth along energy", category="My Lab")
def smooth_energy(data: xr.DataArray, sigma_meV: float = 5.0) -> xr.DataArray:
    return era.image.gaussian_filter(data, sigma={"eV": sigma_meV / 1000})
```

The {func}`~erlab.extensions.routine` decorator leaves the function callable
in Python. In the same directory, try it on a cut named `cut` with
{func}`~erlab.extensions.load_script`. This also checks the annotations
that the Manager uses to create the controls.

```python
from erlab.extensions import load_script

tools = load_script("energy_tools.py")
smoothed = tools.smooth_energy(cut, sigma_meV=5.0)
```

Compare energy distribution curves at the same momentum before and after
smoothing. Narrow peaks can broaden. Return to the original data to
measure linewidths.

(how-to-gui-register-extension)=

## Running the same calculation in the Manager

Choose {menuselection}`Extensions --> Add Script…` and open `energy_tools.py`.
Read the entire script before approving it. Importing a Python file can run
code outside the decorated function.

Select the cut in the Manager. Find {guilabel}`Smooth along energy` under
{guilabel}`Extensions` and use the same width as in Python. The float
annotation on `sigma_meV` gives you a numeric field. The result opens in
another ImageTool. Select its row to check the width in the recorded
operation.

If a script fails to load, use {guilabel}`Show Error Details`. Check the
{ref}`function signature <imagetool-manager-extensions>` and make sure
the Manager's Python environment has the packages you import.

## Changing a shared routine

Suppose you rename `smooth_energy`. Keep the old function name as the
identifier in the decorator so saved operations can still identify it.

```python
@routine(id="smooth_energy", name="Smooth along energy", category="My Lab")
def smooth_edc(data: xr.DataArray, sigma_meV: float = 5.0) -> xr.DataArray:
    return era.image.gaussian_filter(data, sigma={"eV": sigma_meV / 1000})
```

In {menuselection}`Extensions --> Manage Extensions`, choose
{guilabel}`Review Update…`. The changed file needs approval even if the
identifier stayed the same. Keep the earlier source in version control.
To repeat an earlier calculation you may need that exact version.

(how-to-gui-recover-extension)=

## Opening a workspace on another computer

For a moved script, choose {guilabel}`Locate Script…` and select the file
with the original name and contents. If the workspace contains a copy,
open {menuselection}`Extensions --> Workspace Requirements` and choose
{guilabel}`Save and Register Script…`. Review the source before you save
it locally. The Manager runs the registered file.

By default, a workspace includes scripts used by saved operations. If you
disable {guilabel}`Workspace embedding`, share the corresponding `.py`
files with your colleague. See {ref}`how-to-gui-review-workspace-code`
for the separate review of code stored in a workspace.

## Reading a lab file format

For a simple matrix file, the input to the function is a path. Save this
example as `lab_loaders.py`.

```python
from pathlib import Path

import numpy as np
import xarray as xr

from erlab.extensions import loader


@loader(name="Lab text matrix", category="My Lab", extensions=(".txt",))
def load_matrix(path: Path, delimiter: str = ",") -> xr.DataArray:
    values = np.loadtxt(path, delimiter=delimiter, ndmin=2)
    return xr.DataArray(values, dims=("row", "column"))
```

Register the script as above and select {guilabel}`Lab text matrix` when
opening a file. Check the shape against the recorded number of rows and
columns. This example has no energy or angle calibration. For a format
that needs metadata conversion or assembly of several files into a scan,
see {doc}`../../contributing/loaders`.
