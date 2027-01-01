# ImageTool

Inspired by *Image Tool* for Igor Pro, developed by the Advanced Light Source at Lawrence Berkeley National Laboratory, {class}`ImageTool <erlab.interactive.imagetool.ImageTool>` delivers the same efficient workflow, now enhanced by {mod}`xarray` and Python.

(imagetool-features)=

## Key capabilities

- Responsive slicing of multidimensional (up to 4D) {class}`DataArray
  <xarray.DataArray>` objects, including Dask-backed data.
- Unlimited number of cursors with independent binning and code export for each line
  cut.
- Rich colormap controls with power law scaling, symmetric scaling about a center, and
  live color range adjustment.
- Built-in menus for selection, rotation, symmetrization, averaging, interpolation,
  cropping, coordinate reassignment, Fermi edge correction, and other common operations.
- Tight integration with tools such as {ref}`ktool <guide-ktool>`, {ref}`dtool
  <guide-dtool>`, and other tools listed in {ref}`interactive-misc-tools`, all
  accessible from ImageTool’s menus and context menus.
- Seamless integration with {ref}`ImageTool manager <imagetool-manager>` when you need
  to organize top-level ImageTool rows, tools opened from those ImageTools, ImageTool
  windows made by those tools, shared workspaces, or synchronized Jupyter notebooks.

For launch and notebook integration procedures, see
{ref}`how-to-gui-open-data-in-imagetool`.

(imagetool-launch)=
(imagetool-entry-points)=

## Opening ImageTool

ImageTool accepts these Python entry points:

- {meth}`xarray.DataArray.qshow` opens a DataArray with two to four dimensions.

  ```python
  data.qshow()
  ```

- {func}`erlab.interactive.imagetool.itool` opens one object or a list of objects:

  ```python
  import erlab.interactive as eri

  eri.itool(data, cmap="cividis")
  ```

  A list creates multiple windows. Set `link=True` to synchronize their cursor
  positions and bins. A Dataset or DataTree with multiple valid variables opens a
  variable-selection dialog.

- The `%itool` IPython magic opens a variable from the current namespace:

  ```ipython
  %load_ext erlab.interactive
  %itool data
  ```

  The `-m` or `--manager` option sends the new window to ImageTool Manager. Use
  `%itool --help` or `%itool?` for the complete option list.

- The [ERLab extension for VS Code](https://marketplace.visualstudio.com/items?itemName=khan.erlab)
  also opens DataArrays in ImageTool. The extension is also available from
  [Open VSX](https://open-vsx.org/extension/khan/erlab).

ImageTool adds a display axis for one-dimensional input. Singleton dimensions do not
count toward the four-dimensional limit. Input with more than four effective
dimensions opens the {guilabel}`Reduce Dimensions to Open` dialog. Each dimension can
be kept, reduced to one value, or aggregated. The dialog shows the resulting
dimensions and generated Python code before it opens the data.

(imagetool-interface)=

## Interface tour

```{image} ../../images/imagetool_light.png
:align: center
:alt: ImageTool window in light mode
:class: only-light
```

:::{only} format_html

```{image} ../../images/imagetool_dark.png
:align: center
:alt: ImageTool window in dark mode
:class: only-dark
```

:::

Every ImageTool window is built from an {class}`ImageSlicerArea <erlab.interactive.imagetool.viewer.ImageSlicerArea>` plus dockable control panels:

- **Main image and cross-sections** – The central plot renders the current 2D slice. Orthogonal slices and cursor readouts update in real time as you move the cursors.

- **Cursor panel** – Add, remove, and modify cursors here. The coordinates of the active cursor are shown in editable text boxes.

- **Color panel** – Manipulate colormap normalization and appearance.

- **Binning panel** – Set bin widths per dimension and reset them with {material-regular}`settings_backup_restore`. Changes to the bin widths you make while {material-regular}`sync` is toggled are applied to all cursors.

(imagetool-data)=

## Working with dimensions and coordinates

ImageTool accepts image-like data with two to four effective dimensions. An effective
dimension has more than one value. One-dimensional input gains a display axis, and
singleton dimensions do not count toward the limit. Supported inputs include NumPy
arrays, {class}`xarray.DataArray`, {class}`xarray.Dataset`, and
{class}`xarray.DataTree`. Inputs with more than four effective dimensions open a
reduction dialog before ImageTool creates a window.

- The order of dimensions can be swapped using the arrow buttons in the cursor panel.
  The arrow points to the slice that will swap with the main view.

- Non-uniform coordinates are converted with a `_idx` suffix for plotting. Their true values are displayed in the cursor readouts.

- Use {menuselection}`Edit --> Edit Coordinates` to open the {guilabel}`Coordinate
  Editor` dialog. Changing the calibration does not resample the intensity.

  | Coordinate change | Interpretation |
  | --- | --- |
  | {guilabel}`Edit Existing` | {func}`~erlab.analysis.transform.replace_coord` assigns a range or values in the existing order and retains coordinate attributes. |
  | {guilabel}`Scale/Offset` | {func}`~erlab.analysis.transform.affine_coord` scales the original coordinate, then adds the offset. The offset can include another scalar coordinate. |
  | {guilabel}`Add Coordinate` | {func}`~erlab.analysis.transform.assign_coord` takes a scalar or one value per point along a dimension. For text labels, select {guilabel}`Python Literal` and enter a list of strings. |
  | {guilabel}`Remove Coordinates` | {func}`~erlab.analysis.transform.drop_scalar_coords` removes scalar coordinates. |

- Use {menuselection}`Edit --> Edit Attributes` to open the {guilabel}`Attribute Editor`
  dialog. This is a GUI for {meth}`xarray.DataArray.assign_attrs` that lets you change
  existing attributes or add new typed attributes while leaving untouched attributes in
  place. Choose {guilabel}`String`, {guilabel}`Int`, {guilabel}`Float`,
  {guilabel}`Bool`, or {guilabel}`Python literal` when entering values.

- Use {menuselection}`Edit --> Rename…` to open the {guilabel}`Rename Coordinates and
  Dimensions` dialog. This is a GUI for {meth}`xarray.DataArray.rename` that lets you
  rename coordinates and dimensions.

- Use {menuselection}`Edit --> Swap Dimensions` to make an associated coordinate
  the new dimension with {func}`erlab.analysis.transform.swap_to_coords`.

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
it may need to read it to keep a copy. In the Manager, {guilabel}`Size`
in {guilabel}`Details` shows the array size and whether the data are in
memory or split into chunks.

(imagetool-slicing)=

## Slicing and binning

- Drag with the left mouse button to pan. Drag with the right mouse button or use the
  wheel to zoom. Scroll on an individual axis to zoom only that dimension.

- Drag a cursor line to change the slicing position. You can also hold
  {kbd}`Ctrl` and drag on a plot. See {ref}`imagetool-shortcuts` for other gestures.

- Binning displays the average over the selected bin width. Shaded regions beside the
  cursor lines show the averaged range.

- {menuselection}`Edit --> Aggregate…` and {guilabel}`Coarsen` reduce the underlying
  data. Use these operations when the result must contain fewer data points.

For a procedure that synchronizes slices and bins across windows, see
{ref}`how-to-gui-compare-linked-data`.

(imagetool-cursors)=

## Cursor control and context menus

- Multiple cursors can be added to the image using the {material-regular}`add` button in
  the cursor panel. They can each be dragged independently, and their bin widths can be
  set separately in the binning panel. To switch the active cursor, simply click on it
  or select it from the dropdown menu in the cursor panel.
  The {menuselection}`View --> Cursor Control` submenu lists the movement commands.

- Right-click an image or line plot to work with its current selection.
  Hold {kbd}`Alt` while the menu is open. Commands marked {guilabel}`(Crop)`
  then use only the visible range.

  - {guilabel}`Equal aspect ratio` sets the same scale for both image axes.
  - {guilabel}`New Window` opens the selection with its filters and color
    settings. In the Manager, the new window keeps the selection made
    when it opened. Moving the original cursor leaves that selection
    in place. {guilabel}`Update` reapplies it to updated data.
  - {guilabel}`Save data as HDF5…` saves the slice or line profile at the
    active cursor. Use {ref}`File → Save As… <how-to-gui-export-data-from-imagetool>`
    for the full array.
  - {guilabel}`Copy selection code` gives the {ref}`Python expression
    <how-to-gui-copy-imagetool-code>` for the active cursor.
  - {guilabel}`Add Polygon ROI` on an image starts a
    {ref}`path <how-to-gui-extract-polygon-path>` or a
    {ref}`mask <how-to-gui-mask-polygon>`.

  On image plots, the context menu can launch {ref}`goldtool <guide-goldtool>`,
  {ref}`restool <guide-restool>`, {ref}`dtool <guide-dtool>`, {ref}`dntool
  <guide-dntool>`, and {ref}`ftool
  <guide-ftool>`. On line plots, the context menu offers {ref}`ftool <guide-ftool>`.
  Image and line plot context menus can also send the current plot to
  {ref}`Figure Composer <figure-composer>`.

  Tools opened from ImageTool remember the slice or selection that opened them.
  See {ref}`imagetool-manager-nested-results` and {ref}`imagetool-manager-refresh`
  for updating a tool after its input changes.

- Use {menuselection}`View --> Rotation Guidelines` to add guidelines for azimuthal offsets or
  symmetry operations.

  By default, the guideline center moves together with the cursor. Turn off
  {guilabel}`Follow Active Cursor` to move it independently. The center and angle
  set the initial values in the {guilabel}`Rotate` dialog and {guilabel}`ktool`.

- Use {menuselection}`View --> Open ktool` and {menuselection}`View --> Open meshtool` for tools
  launched from the main menu rather than the plot context menu.

- The default color cycle of cursors is user configurable. See
  {doc}`ImageTool settings <settings>`.

- Colors can be changed individually from {menuselection}`View --> Edit Cursor Colors…`, where
  you can choose from a colormap or edit each cursor's color separately.

- Alternatively, the colors of the cursors can be set to follow a specific coordinate
  dynamically based on their positions. This can be enabled from
  {menuselection}`View --> Set Cursor Colors by Coordinate…`.

(imagetool-editing)=

## Data operations

Editing dialogs are available from the {guilabel}`Edit` and {guilabel}`View` menus.
Most editing dialogs can replace the current data or open the result separately. When
ImageTool is managed, {guilabel}`Result Placement` can create a child row, create a
top-level row, or replace the current row.

- {menuselection}`Edit --> Rotate` applies
  {func}`erlab.analysis.transform.rotate`. A visible rotation guideline supplies the
  initial angle and center.
- {menuselection}`Edit --> Select Data…` applies {meth}`xarray.DataArray.isel`,
  {meth}`xarray.DataArray.sel`, and {meth}`xarray.DataArray.qsel` in that order.
  Use indices for `isel`, labels or coordinate ranges for `sel`, and `qsel` for
  the nearest point or an average over a bin.
- {menuselection}`Edit --> Aggregate…` reduces selected dimensions with mean, minimum,
  maximum, or sum. Numeric coordinates use the mean even when intensities are summed.
- {menuselection}`Edit --> Interpolate…` interpolates with `linear` or `nearest`.
  In {guilabel}`Custom Grid`, {func}`erlab.analysis.interpolate.interp` keeps the
  specified target coordinates on refresh. Points outside the input range have
  missing values.
  In {guilabel}`From ImageTool`, select another ImageTool from the Manager tree.
  Leave all matching coordinates checked to use {meth}`xarray.DataArray.interp_like`,
  or check only the coordinates to match with {meth}`xarray.DataArray.interp`.
  The list shows the input and target point counts and the target coordinate range.
  A result in Manager keeps both input tools as dependencies. Update the result
  after an input changes. This mode is available for individual tools in Manager.
- {menuselection}`Edit --> Interpolate Uniform Grid…` uses
  {func}`erlab.analysis.interpolate.interp_uniform` to space a fixed number of
  points between the current endpoints. Descending axes stay descending.
- {menuselection}`Edit --> Sort By…` calls {meth}`xarray.DataArray.sortby` with one or
  more coordinate keys.
- {menuselection}`Edit --> Leading Edge…` searches from the peak for a
  fraction of its height. {guilabel}`Positive` searches toward increasing
  coordinates and {guilabel}`Negative` toward decreasing coordinates, even
  on a descending axis. See {func}`erlab.analysis.interpolate.leading_edge`.
- {menuselection}`Edit --> Coarsen` provides window, boundary, side, coordinate, and
  reduction controls for {meth}`xarray.DataArray.coarsen`. The `exact` boundary
  requires complete groups. `trim` drops a partial group and `pad` fills it with
  missing values.
- {menuselection}`Edit --> Thin` keeps samples at a fixed interval, starting with
  the first. See {meth}`xarray.DataArray.thin`.
- {menuselection}`Edit --> Squeeze…` removes dimensions of size one. Their coordinates
  remain as scalars unless you select {guilabel}`Drop squeezed coordinates`.
- {menuselection}`Edit --> Symmetrize --> Mirror…` applies reflection or
  antisymmetrization about a selected coordinate.
- {menuselection}`Edit --> Symmetrize --> Rotational…` applies rotational
  symmetrization. A visible rotation guideline supplies the initial center and fold
  count.
- {menuselection}`Edit --> Crop` selects data between cursors.
  {menuselection}`Edit --> Crop to View` selects the visible coordinate range.
  On nonuniform axes the recorded bounds are indices.
- {menuselection}`Edit --> Shift…` shifts data along one dimension with a scalar or a
  compatible ImageTool in the same Manager. A managed ImageTool source is recorded as
  a second input to the result. The operation uses
  {func}`erlab.analysis.transform.shift`.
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
- {menuselection}`Edit --> Remove Mesh…` takes the center and two first-order
  peaks of the unpadded Fourier image. Enter indices starting at zero, with
  `alpha` first and `eV` second. Choose {guilabel}`Corrected Data` to keep
  all dimensions or {guilabel}`Extracted Mesh` to inspect the mesh pattern.
- {menuselection}`Edit --> Correct With Edge…` applies a saved fit with
  {func}`erlab.analysis.gold.correct_with_edge`. For an ERLab polynomial
  edge, the Manager records the coefficients. {guilabel}`Update` evaluates
  the polynomial at the current angles. {guilabel}`Copy Full Code` includes
  the coefficients. A serialized model can require code approval.
- {menuselection}`Edit --> Divide by Coordinate…` divides the intensity
  by a real, nonzero coordinate such as the beam current. See
  {func}`erlab.analysis.transform.divide_by_coord`.
- {menuselection}`View --> Normalize…` applies a reversible display filter with area,
  min-max, and baseline options.
- {menuselection}`View --> Gaussian Filter…` applies a reversible, coordinate-aware
  Gaussian display filter.
- {menuselection}`View --> Boxcar Filter…` specifies the filter width in samples.

{guilabel}`Preview` changes only the open view. {guilabel}`Cancel` restores
the accepted display. {guilabel}`OK` applies the filter to the original
data in the window and replaces the previous filter.

{menuselection}`Edit --> Undo` and {menuselection}`Edit --> Redo` move through editing
history. {menuselection}`View --> Reset` removes the active display filter. Opening the
active filter dialog again starts from and replaces its current settings.

See {ref}`how-to-gui-fermi-edge-correction` for the Manager workflow that applies a
fitted reference edge to another measurement.

(imagetool-color)=

## Color and normalization

- Toggle {material-regular}`brightness_auto` to lock the color range to the global data
  min/max and display a colorbar alongside the image. Drag on the colorbar to update
  limits interactively or right-click to type exact bounds.

- Enable {menuselection}`View --> Robust Levels` to set each image's automatic range
  from its 2nd and 98th percentiles. This option applies while {guilabel}`Lock Levels`
  is off and updates as you slice the data.

- With levels locked, right-click the colorbar and choose {guilabel}`Remove Outliers`
  to set fixed limits from the current main image's 2nd and 98th percentiles. The
  resulting limits apply to all images until you change them or unlock levels.

- {material-regular}`vertical_align_center` applies gamma scaling relative to the
  midpoint, which is handy for centered intensity scales such as spin-polarized or
  dichroic data.

- Use {material-regular}`exposure` to flip between normalization behaviors of
  {class}`matplotlib.colors.PowerNorm` and
  {class}`erlab.plotting.colors.InversePowerNorm`.

- By default, only a subset of Matplotlib colormaps is loaded. You can load the whole
  catalog by right-clicking on the colormap drop-down and selecting {guilabel}`Load All
  Colormaps`.

For ROI procedures, see {ref}`how-to-gui-extract-polygon-path` and
{ref}`how-to-gui-mask-polygon`.

For export and settings procedures, see {ref}`imagetool-export`.

(imagetool-shortcuts)=

## Keyboard shortcuts

Most actions advertise their shortcut directly in the menu bar. The table below
highlights common gestures. Replace {kbd}`Ctrl` with {kbd}`⌘` and {kbd}`Alt` with
{kbd}`⌥` on macOS.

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
