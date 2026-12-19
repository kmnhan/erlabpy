# Adding an ImageTool transform

Use this guide for a built-in calculation that takes one displayed array and
returns one array. For a separate analysis window with its own results, see
{doc}`interactive-tools`.

Suppose a user chooses {menuselection}`Edit --> Thin` to keep every second
point along the energy axis. They open a child window, turn off
{guilabel}`Auto` and replace the original scan. The child still shows the
first scan. {guilabel}`Copy Full Code` must reproduce that result, while
{guilabel}`Refresh` must thin the replacement. The transform defines how to
thin an array. The Manager records which array it used and which window to
follow next.

## Defining the calculation

Start with `ThinOperation` in `src/erlab/_provenance/_operations/_analysis.py`.

1. Subclass `CallOperation`. Give the operation a unique, stable `op` string
   and typed fields for the settings. Validate combinations when creating
   the record. Thin stores either one factor or a mapping from dimension names
   to factors. Keep Qt objects and input arrays out of these fields.
2. Return the public calculation from `invocation()`. The same call runs on
   the input array and produces the Python expression. Thin uses
   {meth}`xarray.DataArray.thin` in both modes.

   ```python
   def invocation(self) -> Call:
       if self.mode == "global":
           return Call.method("thin", args=(self.factor,))
       return Call.indexed_method("thin", self.factors)
   ```

   Use `Call.indexed_method` for methods that accept a dimension mapping.
   It can emit `scan.thin(eV=2)` or pass a mapping when a name such as
   `indexers` would bind a method argument. For a public function, use
   `Call.function` with `InputRef("data")` in the argument list.
3. Supply a short description in `derivation_label()` and a Python result
   name in `history_output_name`. Thin uses `"thinned"`. The default dialog
   uses this name to submit a single operation to the Manager.
4. Export the class from `_operations/__init__.py`. Loading this catalog
   registers the class by its `op` value so a workspace can reopen before
   anyone opens the dialog. Add the public call to
   `tests/interactive/imagetool/provenance_ports.csv`.

## Connecting the dialog

Follow `ThinDialog` in `src/erlab/interactive/imagetool/dialogs.py`. Define
the subclass of `DataTransformDialog` in this module so the history editor
can find it. Declare `operation_types = (ThinOperation,)` for Thin.

- Create the controls in `setup_widgets()`. Return the operation from
  `source_transform_operation()`. Set `enable_copy = True` to offer
  {guilabel}`Copy Code`.
- Restore the same controls in `restore_transform_operation()`. Report a
  missing dimension instead of silently choosing another axis.
- Add the menu action in `_mainwindow.py` and open the dialog with
  `execute_dialog()`. For {guilabel}`Batch Operation`, set
  `batch_available = True` on the operation and add the dialog to
  `_BATCH_OPERATION_CATEGORIES` in `manager/_dialogs.py`.

The base dialog applies the operation in standalone ImageTool. In a managed
window it submits the displayed input and the selected
{ref}`result placement <imagetool-manager-result-placement>`. The Manager
checks the batch, records the inputs and restores the calculation on reopen.
Keep execution and Python generation in the operation. Overriding only
`process_data()` would change the standalone path without changing Refresh.

## Recording the result

Suppose another window uses the thinned scan. To show which scan produced
the values on screen, the Manager follows the input revision in the
`Application`. The application also records the xarray options in effect
when the operation ran. To refresh the result, the Manager resolves the
bindings in the `Recipe`. A binding can follow a window or keep a specific
revision. Moving the window in the tree changes only its position.

Submit the operation and its inputs once. Let the graph retain the arrays
needed for recovery. For example, an intermediate result can be calculated
again from a retained scan. The dialog needs no second copy of that array
or a script for its history.

When a Python step consumes a graph result, put the accepted revision ID
in its `ScriptInput`. If the step selects part of the input, keep the raw
revision ID and record the selected result in `resolved_revision_id`.
Two arguments can refer to the same revision. Keep both argument names.
At export, `RecordedHistory` collects the required calculations once,
including those on either side of a Python step.

A batch can install several results before it becomes visible to other
windows. Keep each installation reversible until the Manager has checked
the file versions and the code approval for the whole batch. Send change
notifications after the graph accepts the results.

## Checking the result

Use the cases in `tests/interactive/imagetool/` as examples.

- In `test_provenance.py`, serialize and parse the operation. Execute its
  copied Python in a fresh namespace. Compare both results with an
  independent calculation. For Thin, use a strided slice and check the
  coordinates, name, attributes, dtype and chunk layout.
- Add the dialog and expected calculation to
  `test_transform_submits_displayed_input_once` in
  `manager/provenance/test_derivation_ui.py`. Exercise each supported placement
  with an accepted filter. Check that an incompatible target leaves the
  whole batch unchanged.
- Save and reopen a stale result. Check the copied Python before Refresh and
  the new values afterwards. For an edit followed by another step, see
  `test_reopened_replacement_edits_the_recorded_thin_input` in
  `manager/provenance/test_operation_editing.py`. It changes the factor
  before Aggregate and checks which scan each calculation uses.
