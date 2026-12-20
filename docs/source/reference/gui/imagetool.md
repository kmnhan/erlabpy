# ImageTool

(imagetool-features)=

{class}`ImageTool <erlab.interactive.imagetool.ImageTool>` shows linked
slices and line profiles of a multidimensional array. On a momentum map,
for example, the cursor picks out the two perpendicular cuts and the
energy distribution curve at their intersection. See
{ref}`how-to-gui-analyze-roi-in-imagetool` to take a cut along a path.

The layout follows *Image Tool* for Igor Pro, developed at the Advanced
Light Source at Lawrence Berkeley National Laboratory.

(imagetool-interface)=

## Reading a slice

```{image} ../../images/imagetool_light.png
:align: center
:alt: ImageTool with the main image, perpendicular slices and cursor controls
:class: only-light
```

:::{only} format_html

```{image} ../../images/imagetool_dark.png
:align: center
:alt: ImageTool with the main image, perpendicular slices and cursor controls
:class: only-dark
```

:::

Use the arrows in the cursor panel to exchange a side view with the
main image. On a nonuniform axis, the plot uses an index with the suffix
`_idx`. The cursor readout still gives the physical coordinate.

(imagetool-slicing)=

### Bins and profiles

The shaded interval around a cursor line marks the points averaged into
a slice or profile. For example, widening the energy bin on a
constant-energy map averages more energy channels. The underlying array
keeps its original sampling.

Each cursor has its own bin widths. Enable {material-regular}`sync` in
the binning panel to apply subsequent changes to all cursors. To compare
the same position in several windows, {ref}`link the scans
<how-to-gui-compare-linked-data>`.

(imagetool-cursors)=

### Cursor values and associated coordinates

Use {menuselection}`View --> Plot Associated Coordinates` to overlay a
quantity such as the sample temperature on a line profile. Right-click
the intensity readout in the cursor panel to show that quantity at the
active cursor.

Right-click the profile and choose {guilabel}`Open Associated Coordinate`.
For a multidimensional coordinate, {guilabel}`Displayed Profile` includes
the slice and bin averages. {guilabel}`Full Coordinate` keeps all values.
See {func}`erlab.analysis.transform.select_coord`.

### Keeping a selection

Right-click a plot to work with its slice or profile. {guilabel}`New
Window` keeps the current selection and color settings. In the Manager,
moving the original cursor leaves this selection fixed. {guilabel}`Refresh`
applies it to updated data.

- To restrict a selection to the visible range, hold {kbd}`Alt` and
  look for {guilabel}`(Crop)` next to the action.
- To keep one slice, choose {guilabel}`Save data as HDF5…` in the plot
  menu. To keep the full array, use
  {ref}`File → Save As… <how-to-gui-export-data-from-imagetool>`.
- To reproduce the selection in a notebook, see
  {ref}`how-to-gui-copy-imagetool-code`. To reuse the plot, see
  {ref}`how-to-gui-figure-composer`.

(imagetool-color)=

## Colors and display filters

Color settings change how intensity maps to color. They leave the
numerical values unchanged. A fixed range is useful when comparing
intensity across slices.

| Setting | Effect |
| --- | --- |
| {guilabel}`Robust Levels` | With levels unlocked, each image uses its own 2nd and 98th percentiles. The limits follow the slice. |
| {guilabel}`Lock Levels` | All images share fixed limits. Drag on the colorbar or right-click it to enter exact values. |
| {guilabel}`Remove Outliers` on the locked colorbar | Set fixed limits from the current main image's 2nd and 98th percentiles. |
| {guilabel}`Centered Scaling` | Apply gamma symmetrically about the midpoint. For a difference map, choose equal positive and negative limits to center the scale at zero. |
| {guilabel}`High Contrast` | Switch between {class}`matplotlib.colors.PowerNorm` and {class}`erlab.plotting.colors.InversePowerNorm`. |

A **display filter** changes the values available to subsequent
calculations. In {guilabel}`View`, {guilabel}`Gaussian Filter…` uses
coordinate units, {guilabel}`Boxcar Filter…` uses sample counts and
{guilabel}`Normalize…` can rescale the intensity or subtract a baseline.

{guilabel}`Preview` affects only the open view. Accepting a filter
replaces the previous filter. For example, applying a boxcar filter
after normalization averages the original samples. Reopen the active
filter to adjust it, choose {menuselection}`Edit --> Undo` to return to
the previous filter, or {menuselection}`View --> Reset` to see the
unfiltered data. See {ref}`imagetool-manager-result-placement` for
the effect on existing results.

(imagetool-data)=

## Coordinates and metadata

Use {menuselection}`Edit --> Edit Coordinates` to change the calibration
without resampling the measured intensity. For example, a correction
to the energy zero at every angle can be a single offset. A Fermi edge
that curves across the detector needs an
{ref}`angle-dependent correction <how-to-gui-fermi-edge-correction>`.

| Coordinate change | Interpretation |
| --- | --- |
| {guilabel}`Edit Existing` | {func}`~erlab.analysis.transform.replace_coord` assigns a range or values in the existing order and retains coordinate attributes. |
| {guilabel}`Scale/Offset` | {func}`~erlab.analysis.transform.affine_coord` scales the original coordinate, then adds the offset. The offset can include another scalar coordinate. |
| {guilabel}`Add Coordinate` | {func}`~erlab.analysis.transform.assign_coord` takes a scalar or one value per point along a dimension. For labels, use a Python list such as `["LH", "LV"]`. |
| {guilabel}`Remove Coordinates` | {func}`~erlab.analysis.transform.drop_scalar_coords` removes scalar coordinates. |

{menuselection}`Edit --> Swap Dimensions` makes a coordinate such as the
calibrated angle the new dimension with
{func}`erlab.analysis.transform.swap_to_coords`. {guilabel}`Rename…`
only changes names. Use {guilabel}`Edit Attributes` for metadata such as
the analyzer work function. For several scans, see
{ref}`how-to-gui-correct-loaded-metadata`.

(imagetool-editing)=

## Data operations

The {guilabel}`Edit` menu creates a result that you can keep separately
or use to replace the current array. In a managed window, see
{ref}`imagetool-manager-result-placement`.

### Selection and sampling

{guilabel}`Select Data…` applies three types of selection in order.
{meth}`xarray.DataArray.isel` uses indices, {meth}`xarray.DataArray.sel`
uses exact coordinates or ranges, and {meth}`xarray.DataArray.qsel`
can find the nearest point or average a bin of the specified width.

{guilabel}`Crop` keeps the interval between cursors. {guilabel}`Crop to
View` keeps the visible range. Both include the endpoints. A crop on a
nonuniform axis records indices.

| Desired result | Operation |
| --- | --- |
| One value per remaining coordinate | {guilabel}`Aggregate…` reduces whole dimensions. Numeric coordinates use their mean even when the intensities are summed. |
| One value per group of adjacent samples | {guilabel}`Coarsen` uses {meth}`xarray.DataArray.coarsen`. Discard an incomplete group with `trim` or fill it with missing values using `pad`. |
| Every second sample, starting at the first | {guilabel}`Thin` with a factor of 2 uses {meth}`xarray.DataArray.thin` without averaging. |
| A grid with specified coordinates | {guilabel}`Interpolate…` uses linear or nearest neighbor interpolation. {guilabel}`From ImageTool` can {ref}`follow a reference scan <how-to-gui-keep-source-after-transform>`. |
| Even spacing over the current range | {guilabel}`Interpolate Uniform Grid…` uses {func}`~erlab.analysis.interpolate.interp_uniform`. Descending axes stay descending. |

### Alignment and corrections

{menuselection}`View --> Rotation Guidelines` sets a center and angle
for {func}`rotation <erlab.analysis.transform.rotate>`. Rotational
symmetrization uses the center and fold count. Check the symmetry of
the measured intensity before averaging equivalent directions.

{guilabel}`Shift…` moves spectra along a dimension using a scalar or
another ImageTool as the offset. {guilabel}`Correct With Edge…` applies
a saved fit with {func}`erlab.analysis.gold.correct_with_edge`. For an
ERLab polynomial edge, the Manager records the coefficients and evaluates
them at the current angles on refresh. A serialized model may require
code approval.

{guilabel}`Divide by Coordinate…` can normalize the intensity by a beam
current measured at each point. The divisor must be real and nonzero.
{guilabel}`Leading Edge…` searches from the peak for a fraction of its
height. {guilabel}`Positive` means increasing coordinate values even on
a descending axis. See {func}`erlab.analysis.interpolate.leading_edge`.

For a preview before processing a full scan, see the
{ref}`interactive tools <interactive-misc-tools>`. Open
{ref}`ktool <guide-ktool>` and {ref}`meshtool <guide-meshtool>` from
{guilabel}`View`. Right-click an image for the other analysis tools.

### Large arrays

{menuselection}`Dask --> Chunk…` changes how an array is divided for
processing. {guilabel}`Auto Chunk` lets Dask choose the sizes. Its choice
can change with the shape of the input. {guilabel}`Load Into Memory` reads
the entire array. These actions apply to the source before the display
filter. If the Manager cannot reconstruct the original input from a file,
it may need to read it to keep a copy.

(imagetool-shortcuts)=

## Mouse and keyboard shortcuts

On macOS use {kbd}`⌘` for {kbd}`Ctrl` and {kbd}`⌥` for {kbd}`Alt`.

| Gesture | Effect |
| --- | --- |
| Left drag or right drag | Pan or zoom, respectively. Scroll on an axis to zoom that dimension alone. |
| {kbd}`Ctrl` and left drag | Move the active cursor. Add {kbd}`Alt` to move all cursors. |
| {kbd}`Alt` and drag a cursor line | Move all cursors along that axis. |
| {kbd}`Ctrl+Shift+C` or {kbd}`Ctrl+Alt+C` | Copy cursor coordinates or indices as Python literals. |

(imagetool-launch)=
(imagetool-entry-points)=

## Opening ImageTool

{meth}`xarray.DataArray.qshow`, {func}`erlab.interactive.itool` and
the `%itool` IPython command open data from Python. The
[VS Code extension](https://marketplace.visualstudio.com/items?itemName=khan.erlab)
is also available on [Open VSX](https://open-vsx.org/extension/khan/erlab).
For an example, see {ref}`how-to-gui-open-data-in-imagetool`.

ImageTool displays up to four dimensions with more than one point. It
adds a display axis to a line profile. For a larger scan,
{guilabel}`Reduce Dimensions to Open` previews the result of selecting
or averaging dimensions. For a {class}`~xarray.Dataset` or
{class}`~xarray.DataTree` with several suitable arrays, select the
variables to open.
