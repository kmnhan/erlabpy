# Adding an ImageTool transform

Suppose a user chooses {menuselection}`Edit --> Thin` to keep every
second energy channel. They open the result in a child window, turn
off {guilabel}`Auto` and replace the original scan. Which scan should
{guilabel}`Copy Full Code` use?

The child still shows the first scan. Copied code must reproduce that
result. {guilabel}`Refresh` must apply the same selection to the replacement.
Follow Thin through the calculation, dialog and Manager to see where each
decision belongs. For an analysis window with its own controls and
results, see {doc}`interactive-tools`.

## Starting with the calculation

The public operation is {meth}`xarray.DataArray.thin`. Thinning keeps
selected samples without averaging adjacent channels. Try this check
from the repository root before opening a window.

```python
import xarray as xr

from erlab._provenance._model import parse_tool_provenance_operation
from erlab._provenance._operations import ThinOperation

scan = xr.DataArray(
    [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],
    dims=("kx", "eV"),
    coords={"kx": [-0.1, 0.1], "eV": [-0.04, -0.03, -0.02, -0.01, 0.0]},
    name="intensity",
)
step = ThinOperation(mode="per_dim", factors={"eV": 2})
restored = parse_tool_provenance_operation(step.model_dump(mode="json"))
expected = scan.isel(eV=slice(None, None, 2))
xr.testing.assert_identical(restored.apply(scan), expected)

namespace = {"scan": scan}
exec(f"thinned = {restored.expression_code('scan')}", namespace)
xr.testing.assert_identical(namespace["thinned"], expected)
```

Both results have energies of −40, −20 and 0 meV. The strided slice gives
an independent check on both the operation and its Python expression,
`scan.thin(eV=2)`.

Open `ThinOperation` in `src/erlab/_provenance/_operations/_analysis.py`.
The operation records the settings needed to repeat the calculation.
Its `invocation()` describes one call that `CallOperation` can execute or
render as Python.

```python
def invocation(self) -> Call:
    if self.mode == "global":
        return Call.method("thin", args=(self.factor,))
    return Call.indexed_method("thin", self.factors)
```

`Call.indexed_method` can pass a mapping if a dimension name would bind
a method argument. For a public function, use `Call.function` with
`InputRef("data")` where the input array belongs.

For your own operation, give `op` a stable, unique value. Type and validate
the settings so an incomplete record fails before execution. Keep input
arrays and Qt objects out of the settings. Use `derivation_label()` for
the history label and `history_output_name` for the result variable.

Export the class from `_operations/__init__.py`. A workspace can then
resolve `op` before the dialog has ever opened. Add the public call to
`tests/interactive/imagetool/provenance_ports.csv`.

## Connecting the dialog

Open `ThinDialog` in `src/erlab/interactive/imagetool/dialogs.py`.
Select just `eV` and set the factor to two. Trace that value in both
directions.

- On acceptance, `source_transform_operation()` reads the controls
  created in `setup_widgets()`. It returns the same `ThinOperation` you
  used above.
- When the user edits the step, `operation_types = (ThinOperation,)`
  identifies the dialog. `restore_transform_operation()` selects `eV`
  and restores the factor. If the dimension is missing, report the
  problem before applying the edit.

Define your `DataTransformDialog` subclass in the same module. Set
`enable_copy = True` and open it with `execute_dialog()` from
`_mainwindow.py`. The base class runs the operation in standalone
ImageTool. In the Manager it submits the displayed input and the chosen
{ref}`result placement <imagetool-manager-result-placement>`. A separate
calculation in `process_data()` would bypass this path on refresh.

For {guilabel}`Batch Operation` support, set `batch_available = True` on
the operation and add the dialog to `_BATCH_OPERATION_CATEGORIES` in
`manager/_dialogs.py`.

## Checking the result after replacement

Open a filtered scan and thin it into a child window. Disable automatic
updates, replace the scan, then save and reopen the workspace. Check both
sides of the original question.

| Action | Expected result | Where the Manager gets the input |
| --- | --- | --- |
| {guilabel}`Copy Full Code` before refresh | Every second channel of the first displayed scan | The `Application` records the input revision and xarray options used for the calculation. |
| {guilabel}`Refresh` | Every second channel of the replacement | The `Recipe` follows the current window or a fixed revision, according to its input binding. |

The Manager graph owns these records and retains the arrays needed for
recovery. The dialog submits the operation once. It needs neither a
history script nor its own saved copy of the scan.

Add your case to `test_transform_submits_displayed_input_once` in
`tests/interactive/imagetool/manager/provenance/test_derivation_ui.py`.
For a batch, include an incompatible window and check that every target
keeps its old values. For an edit followed by another operation, see
`test_reopened_replacement_edits_the_recorded_thin_input` in
`test_operation_editing.py`. It changes the factor before aggregation
and checks the input to each step.
