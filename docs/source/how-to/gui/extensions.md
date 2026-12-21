(how-to-gui-manager-extensions)=

# Manager extensions

An extension is a Python script that adds an analysis routine or a
file loader to ImageTool Manager. See {ref}`imagetool-manager-extensions`
for the supported signatures and parameter types.

## Writing an analysis routine

Save this routine in `gaussian_tools.py`.

```python
from typing import Literal

import xarray as xr

import erlab.analysis as era
from erlab.extensions import routine


@routine(
    name="Gaussian convolution",
    category="My Lab",
    summary="Apply a coordinate-aware Gaussian convolution.",
)
def gaussian_convolution(
    data: xr.DataArray,
    sigma: float = 0.01,
    mode: Literal["nearest", "reflect", "constant"] = "nearest",
) -> xr.DataArray:
    return era.image.gaussian_filter(data, sigma=sigma, mode=mode)
```

The first parameter receives the selected ImageTool data. The Manager
creates a numeric field for `sigma` and a list of choices for `mode`.
This routine uses the same Gaussian standard deviation along each
dimension, in the units of that dimension.

You can call the decorated function directly on an existing
{class}`~xarray.DataArray`.

```python
from gaussian_tools import gaussian_convolution

filtered = gaussian_convolution(data, sigma=0.02)
```

Use {func}`~erlab.extensions.load_script` to check the saved script.

```python
from erlab.extensions import load_script

gaussian_tools = load_script("gaussian_tools.py")
filtered = gaussian_tools.gaussian_convolution(data, sigma=0.02)
```

The loader validates all decorated functions. If a signature is invalid,
the error identifies the function and parameter.

## Preserving a capability ID

By default, the function name identifies a routine or loader. If you
rename a function that saved operations use, set `id` to the original
name.

```python
@routine(id="normalize", name="Normalize", category="My Lab")
def normalize_data(data: xr.DataArray) -> xr.DataArray:
    return data / data.max()
```

This preserves the ID `normalize`. To repeat an earlier calculation, you
also need the exact script version that produced it.

## Writing a file loader

For a format that one function can read into an xarray object, use a loader.
Save this example in `lab_loaders.py`.

```python
from pathlib import Path

import numpy as np
import xarray as xr

from erlab.extensions import loader


@loader(
    name="Lab text matrix",
    category="My Lab",
    summary="Load a numeric text matrix.",
    extensions=(".txt",),
)
def load_lab_text(path: Path, delimiter: str = ",") -> xr.DataArray:
    values = np.loadtxt(path, delimiter=delimiter, ndmin=2)
    return xr.DataArray(values, dims=("row", "column"))
```

Test the saved script with a tab-separated matrix.

```python
from pathlib import Path

from erlab.extensions import load_script

lab_loaders = load_script("lab_loaders.py")
loaded = lab_loaders.load_lab_text(Path("scan.txt"), delimiter="\t")
```

Use {doc}`../../contributing/loaders` when the format needs scan identification,
metadata normalization, multiple-file assembly, or reusable loader configuration.

## Adding dependencies

Install dependencies in the Python environment that starts the Manager,
then import them in the extension. Put shared modules in an installed
package. The Manager does not add the script directory to the import path.

For the standalone Manager, use bundled packages or
{ref}`build a standalone application <build-from-source>` that includes
the dependency.

(how-to-gui-register-extension)=

## Registering a script

1. In the Manager, choose {menuselection}`Extensions --> Add Script…` and
   select the `.py` file.
2. Review the whole script before approving it. Python can run code
   outside the decorated functions when it imports the file.

Each registered script needs a unique file name. The Manager ignores
differences in case.

## Running an analysis routine

Select one ImageTool row and choose the routine from {guilabel}`Extensions`.
Set its parameters and select {guilabel}`OK`. The Manager opens the result
in a new ImageTool and records the operation.

## Loading a file

In the Manager file dialog or Data Explorer, choose the file filter supplied
by the loader. Select the file and enter any loader parameters.
See {ref}`how-to-gui-manager-open` for loading options.

## Approving a script update

1. Choose {menuselection}`Extensions --> Manage Extensions`.
2. Select the script marked {guilabel}`Approval required` and choose
   {guilabel}`Review Update…`.
3. Review the source and select {guilabel}`OK` to approve the change.

If validation fails, choose {guilabel}`Show Error Details`. Correct the
script before reviewing it again.

## Locating a moved script

1. In {guilabel}`Extension Scripts Not Found`, select the missing script
   and choose {guilabel}`Locate Script…`.
2. Select the file at its new location. Its name and contents must match
   the approved script.

If the contents changed, restore the approved file first. Then edit it
and review the update.

## Selecting workspace embedding

In {menuselection}`Extensions --> Manage Extensions`, select the script
and set {guilabel}`Workspace embedding`. The default includes the source
when a saved operation uses it. If you choose {guilabel}`Never embed`,
keep a separate copy of the approved version. See
{ref}`imagetool-manager-extensions` for all options.

(how-to-gui-recover-extension)=

## Recovering a script from a workspace

1. Choose {menuselection}`Extensions --> Workspace Requirements`.
2. Select an unavailable extension with an embedded copy and choose
   {guilabel}`Save and Register Script…`.
3. Review the source and save it as a local `.py` file.

The Manager runs the registered file. For other code stored in a
workspace, see {ref}`how-to-gui-review-workspace-code`.

## Sharing an extension

Share the `.py` source file. Use a version control system when several users must track
changes to the same script. Each user registers a local copy in the Manager.

## Troubleshooting a script

- Run {func}`~erlab.extensions.load_script` to display import and signature errors.
- Confirm that each imported package is in the Manager environment.
- Compare the decorated functions with the {ref}`signature requirements
  <imagetool-manager-extensions>`.
