# ImageTool

{class}`ImageTool <erlab.interactive.imagetool.ImageTool>` displays slices
and line profiles of multidimensional data. Its design draws on *Image Tool*
for Igor Pro, developed at the Advanced Light Source at Lawrence Berkeley
National Laboratory.

(imagetool-features)=

## Key capabilities

Use several cursors to compare slices and line profiles in one window.
Each cursor has its own bin widths. ImageTool can open Dask arrays, so you
can explore large scans without loading the full array into memory.

The plot menus give access to {ref}`analysis tools <interactive-misc-tools>`
and the Python code for each selection. The {ref}`ImageTool Manager
<imagetool-manager>` links windows, records calculations, and saves sessions.

(imagetool-launch)=
(imagetool-entry-points)=

## Opening ImageTool

{meth}`xarray.DataArray.qshow` opens ImageTool for arrays with two to
four dimensions. Use {func}`erlab.interactive.itool` for other dimensions
or to open {ref}`linked windows <how-to-gui-compare-linked-data>`.

```python
import erlab.interactive as eri

data.qshow()
eri.itool([data_a, data_b], link=True)
```

In IPython, load the extension once per session. Add `-m` to send the array
to a running Manager.

```ipython
%load_ext erlab.interactive
%itool data
```

The [ERLab extension for VS Code](https://marketplace.visualstudio.com/items?itemName=khan.erlab)
also opens arrays in ImageTool. It is available on
[Open VSX](https://open-vsx.org/extension/khan/erlab).
See {ref}`how-to-gui-open-data-in-imagetool` for notebook integration.

ImageTool accepts NumPy arrays, {class}`xarray.DataArray`,
{class}`xarray.Dataset`, and {class}`xarray.DataTree`. For a Dataset or
DataTree with several suitable arrays, select the variables to open.

`itool` adds a display axis for one-dimensional data. It counts only
dimensions with more than one value toward the four-dimensional limit.
For larger arrays, {guilabel}`Reduce Dimensions to Open` previews the
result and the Python code for selecting or aggregating dimensions.

(imagetool-interface)=

## Interface tour

```{image} ../../images/imagetool_light.png
:align: center
:alt: ImageTool with a central image, perpendicular slices, and cursor controls
:class: only-light
```

:::{only} format_html

```{image} ../../images/imagetool_dark.png
:align: center
:alt: ImageTool with a central image, perpendicular slices, and cursor controls
:class: only-dark
```

:::

The main image shows the current two-dimensional slice. The surrounding
plots show perpendicular slices and line profiles through the cursors.
The {class}`ImageSlicerArea <erlab.interactive.imagetool.viewer.ImageSlicerArea>`
updates these plots as you move a cursor.

Use the dockable panels to set the cursor coordinates, adjust bin widths,
and change the color scale. The arrows in the cursor panel exchange the
main image with the indicated side view.

(imagetool-data)=

## Working with dimensions and coordinates

On a nonuniform axis, ImageTool plots the samples at equal spacing and
adds `_idx` to the axis name. The cursor readout gives the physical
coordinate. Use that value when you need the measured angle or energy.

{menuselection}`Edit --> Edit Coordinates` changes the calibration
without resampling the intensity.

| Coordinate change | Interpretation |
| --- | --- |
| {guilabel}`Edit Existing` | {func}`~erlab.analysis.transform.replace_coord` assigns a range or values in the existing order and retains coordinate attributes. |
| {guilabel}`Scale/Offset` | {func}`~erlab.analysis.transform.affine_coord` scales the original coordinate, then adds the offset. The offset can include another scalar coordinate. |
| {guilabel}`Add Coordinate` | {func}`~erlab.analysis.transform.assign_coord` takes a scalar or one value per point along a dimension. For text labels, select {guilabel}`Python Literal` and enter a list of strings. |
| {guilabel}`Remove Coordinates` | {func}`~erlab.analysis.transform.drop_scalar_coords` removes scalar coordinates. |

{menuselection}`Edit --> Swap Dimensions` makes a coordinate such as the
calibrated angle the new dimension with
{func}`erlab.analysis.transform.swap_to_coords`. {guilabel}`Rename…`
only changes names. Use {menuselection}`Edit --> Edit Attributes` to change
metadata such as the analyzer work function. For several scans, see
{ref}`how-to-gui-correct-loaded-metadata`.

Use {menuselection}`View --> Plot Associated Coordinates` to overlay a
numeric coordinate, such as sample temperature, on a line profile.
Right-click the intensity readout in the cursor panel to show the
coordinate at the active cursor.

Right-click a profile and choose {guilabel}`Open Associated Coordinate`.
A one-dimensional coordinate opens directly. For a multidimensional
coordinate, {guilabel}`Displayed Profile` uses the current slice and bins.
{guilabel}`Full Coordinate` opens the entire coordinate. The copied code
uses {func}`erlab.analysis.transform.select_coord`.

{menuselection}`Dask --> Chunk…` changes how an array is divided for
processing. {guilabel}`Auto Chunk` lets Dask choose the sizes. Its choice
can change with the shape of the input. {guilabel}`Load Into Memory` reads
the entire array. These actions apply to the source before the display
filter. If the Manager cannot reconstruct the original input from a file,
it may need to read it to keep a copy.

(imagetool-slicing)=

## Slicing and binning

Drag a cursor line to move the slice. To position the active cursor
anywhere on a plot, hold {kbd}`Ctrl` and drag with the left mouse button.
See {ref}`imagetool-shortcuts` for the other gestures.

The shaded interval around a cursor line shows which points ImageTool
averages into the slice or profile. Set a bin width for each dimension
in the binning panel. Enable {material-regular}`sync` to apply subsequent
changes to all cursors. Use {material-regular}`settings_backup_restore`
to reset the widths.

To reduce the number of samples in the output array, see
{ref}`Aggregate and Coarsen <imagetool-editing>`.

(imagetool-cursors)=

## Cursor control and context menus

Use {material-regular}`add` in the cursor panel to add a cursor. Click
a cursor or select it in the panel to make it active. The
{menuselection}`View --> Cursor Control` submenu lists the movement commands.

Choose {menuselection}`View --> Edit Cursor Colors…` to set individual colors.
{menuselection}`View --> Set Cursor Colors by Coordinate…` assigns colors
from the coordinate value at each cursor. See {doc}`settings` for the
default color cycle.

Right-click an image or line plot to work with its current selection.
Hold {kbd}`Alt` while the menu is open. Commands marked {guilabel}`(Crop)`
then use only the visible range.

- {guilabel}`New Window` opens the selection with its filters and color
  settings. In the Manager, the new window keeps the selection made
  when it opened. Moving the original cursor leaves that selection
  in place. {guilabel}`Refresh` reapplies it to updated data.
- {guilabel}`Save data as HDF5…` saves the slice or line profile at the
  active cursor. Use {ref}`File → Save As… <how-to-gui-export-data-from-imagetool>`
  for the full array.
- {guilabel}`Copy selection code` gives the {ref}`Python expression
  <how-to-gui-copy-imagetool-code>` for the active cursor.
- {guilabel}`Add Polygon ROI` on an image starts a
  {ref}`path <how-to-gui-extract-polygon-path>` or a
  {ref}`mask <how-to-gui-mask-polygon>`.
- Image plots can open {ref}`guide-goldtool`, {ref}`guide-restool`,
  {ref}`guide-dtool`, {ref}`guide-dntool`, and {ref}`guide-ftool`.
  Line plots can open ftool. In the Manager, both types of plot can
  send the selection to {ref}`Figure Composer <figure-composer>`.

Use {menuselection}`View --> Open ktool` or
{menuselection}`View --> Open meshtool` for tools that work with the
full array. See {ref}`imagetool-manager-refresh` for updating a tool
after its input changes.

(imagetool-editing)=

## Data operations

The {guilabel}`Edit` menu creates a result that can replace the active
array or open in a separate window. In the Manager, see
{ref}`imagetool-manager-result-placement`.

Use {menuselection}`View --> Rotation Guidelines` to set a center and
angle for {menuselection}`Edit --> Rotate`
({func}`erlab.analysis.transform.rotate`). The center follows the cursor
by default. Turn off {guilabel}`Follow Active Cursor` to move it independently.
Rotational symmetrization uses the center and fold count.

- {menuselection}`Edit --> Convert to kspace…` converts emission angles to
  momentum. Check the input coordinates, normal emission angles and work
  function. If the output array exceeds available memory, reduce the momentum
  range or increase the grid spacing.
- {menuselection}`Edit --> Image Derivative…` applies a derivative, scaled
  Laplace, curvature or minimum gradient. For a derivative or 1D curvature,
  choose the dimension along which to differentiate.
- {menuselection}`Edit --> Denoise…` processes each plane defined by `eV`
  and the selected angle dimension. Choose the model and grid size.
  Leave {guilabel}`Restore original grid` checked to keep the input coordinates.
  For Dask arrays, keep each of these two dimensions in one chunk.
- {menuselection}`Edit --> Remove Mesh…` takes the center and two first-order
  peaks of the unpadded Fourier image. Enter indices starting at zero, with
  `alpha` first and `eV` second. Choose {guilabel}`Corrected Data` to keep
  all dimensions or {guilabel}`Extracted Mesh` to inspect the mesh pattern.
- {menuselection}`Edit --> Correct With Edge…` applies a saved fit with
  {func}`erlab.analysis.gold.correct_with_edge`. For an ERLab polynomial
  edge, the Manager records the coefficients. {guilabel}`Refresh` evaluates
  the polynomial at the current angles. {guilabel}`Copy Full Code` includes
  the coefficients. A serialized model can require code approval.
- {menuselection}`Edit --> Shift…` moves the data along one dimension with
  {func}`erlab.analysis.transform.shift`. Supply a scalar or select another
  ImageTool in the Manager as a second input.
- {menuselection}`Edit --> Divide by Coordinate…` divides the intensity
  by a real, nonzero coordinate such as the beam current. See
  {func}`erlab.analysis.transform.divide_by_coord`.
- {menuselection}`Edit --> Leading Edge…` searches from the peak for a
  fraction of its height. {guilabel}`Positive` searches toward increasing
  coordinates and {guilabel}`Negative` toward decreasing coordinates, even
  on a descending axis. See {func}`erlab.analysis.interpolate.leading_edge`.
- {menuselection}`Edit --> Symmetrize --> Mirror…` reflects or antisymmetrizes
  data about a coordinate. {menuselection}`Edit --> Symmetrize --> Rotational…`
  averages equivalent orientations.

{guilabel}`Select Data…` applies three kinds of selection in order.
{meth}`xarray.DataArray.isel` uses indices, {meth}`xarray.DataArray.sel`
uses exact labels or ranges, and {meth}`xarray.DataArray.qsel` can select
the nearest point or average a bin around it. A point or bin removes
one dimension. Leave two to four dimensions in the result.

| Selection or sampling command | Effect |
| --- | --- |
| {guilabel}`Crop` and {guilabel}`Crop to View` | Keep the interval between cursors or the visible range, including endpoints. On nonuniform axes the recorded bounds are indices. |
| {guilabel}`Aggregate…` | Reduce whole dimensions by taking the mean, minimum, maximum, or sum. Numeric coordinates use the mean even when intensities are summed. |
| {guilabel}`Coarsen` | Group adjacent samples with {meth}`xarray.DataArray.coarsen`. Choose separate reductions for data and coordinates. `exact` requires complete groups. `trim` drops a partial group and `pad` fills it with missing values. |
| {guilabel}`Thin` | Keep samples at a fixed interval, starting with the first. A factor of two keeps every other sample without averaging. See {meth}`xarray.DataArray.thin`. |
| {guilabel}`Squeeze…` | Remove dimensions of size one. Their coordinates remain as scalars unless you select {guilabel}`Drop squeezed coordinates`. |
| {guilabel}`Sort By…` | Sort by one or more coordinates with {meth}`xarray.DataArray.sortby`. For keys on the same dimension, later keys break ties. |

{guilabel}`Interpolate…` offers linear and nearest neighbor interpolation.
With {guilabel}`Custom Grid`, {func}`erlab.analysis.interpolate.interp`
keeps the specified target coordinates on refresh. Points outside the
input range have missing values. In the Manager, {guilabel}`From ImageTool`
follows the grid of a second window. Match all common dimensions with
{meth}`xarray.DataArray.interp_like` or selected dimensions with
{meth}`xarray.DataArray.interp`.

{guilabel}`Interpolate Uniform Grid…` uses
{func}`erlab.analysis.interpolate.interp_uniform` to space a fixed number
of points between the current endpoints. Descending axes stay descending.

The {guilabel}`View` menu provides three display filters.
{guilabel}`Normalize…` offers area, min–max, and baseline options.
{guilabel}`Gaussian Filter…` uses coordinate units.
{guilabel}`Boxcar Filter…` uses sample counts.

{guilabel}`Preview` changes only the open view. {guilabel}`Cancel` restores
the accepted display. {guilabel}`OK` applies the filter to the original
data in the window and replaces the previous filter. For example, if you
normalize a scan and then apply a boxcar filter, ImageTool averages the
original samples.

Reopen the active filter to edit its settings. {menuselection}`View --> Reset`
removes the filter. Use {menuselection}`Edit --> Undo` and
{menuselection}`Edit --> Redo` to move through the display history.

See {ref}`how-to-gui-fermi-edge-correction` for the Manager workflow that applies a
fitted reference edge to another measurement.

(imagetool-color)=

## Color and normalization

| Setting | Effect |
| --- | --- |
| {guilabel}`Robust Levels` | With levels unlocked, each image uses its own 2nd and 98th percentiles. The limits follow the slice. |
| {guilabel}`Lock Levels` | All images share fixed limits. Drag on the colorbar or right-click it to enter exact values. |
| {guilabel}`Remove Outliers` on the locked colorbar | Set fixed limits from the current main image's 2nd and 98th percentiles. |
| {guilabel}`Centered Scaling` | Apply gamma symmetrically about the midpoint. For a difference map, choose equal positive and negative limits to center the scale at zero. |
| {guilabel}`High Contrast` | Switch between {class}`matplotlib.colors.PowerNorm` and {class}`erlab.plotting.colors.InversePowerNorm`. |

Right-click the colormap list and select {guilabel}`Load All Colormaps`
to load the full Matplotlib collection.

(imagetool-shortcuts)=

## Keyboard shortcuts

On macOS, use {kbd}`⌘` for {kbd}`Ctrl` and {kbd}`⌥` for {kbd}`Alt`.

| Shortcut | Action |
| --- | --- |
| Left drag | Pan |
| Right drag or mouse wheel | Zoom |
| Scroll on an axis | Zoom only that dimension |
| {kbd}`Ctrl` and left drag | Move the active cursor |
| {kbd}`Ctrl+Alt` and left drag | Move all cursors |
| {kbd}`Alt` and drag a cursor line | Move all cursors along that axis |
| {kbd}`Shift` and an arrow key | Move the active cursor by one sample |
| {kbd}`Ctrl+Shift` and an arrow key | Move the active cursor by ten samples |
| {kbd}`Ctrl+Shift+C` | Copy cursor coordinates as Python values |
| {kbd}`Ctrl+Alt+C` | Copy cursor indices as Python integers |
