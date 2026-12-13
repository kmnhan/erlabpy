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

- {meth}`xarray.DataArray.qshow` opens a DataArray:

  ```python
  data.qshow(link=True)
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

  ```python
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

- Open {menuselection}`Edit --> Edit Coordinates` to change the coordinates
  without changing the measured intensities.

  - In {guilabel}`Edit Existing`, enter values or set the range. The editor
    uses {func}`erlab.analysis.transform.replace_coord` to keep the coordinate
    attributes and order.
  - Use {guilabel}`Scale/Offset` for a numeric scalar or 1D coordinate.
    {func}`erlab.analysis.transform.affine_coord` scales the original values
    and adds the offset. You can add or subtract a scalar coordinate as
    part of the offset.
  - In {guilabel}`Add Coordinate`, give the new coordinate a unique name.
    Supply a scalar or one value per point along a dimension. For text labels,
    select {guilabel}`Python Literal` and enter a list such as
    `["LH", "LV"]` for two points. The editor uses
    {func}`erlab.analysis.transform.assign_coord`.
  - In {guilabel}`Remove Coordinates`, select one or more scalar coordinates.
    {func}`erlab.analysis.transform.drop_scalar_coords` checks that each
    selected coordinate is still scalar before removal.

- Use {menuselection}`Edit --> Edit Attributes` to open the {guilabel}`Attribute Editor`
  dialog. This is a GUI for {meth}`xarray.DataArray.assign_attrs` that lets you change
  existing attributes or add new typed attributes while leaving untouched attributes in
  place. Choose {guilabel}`String`, {guilabel}`Int`, {guilabel}`Float`,
  {guilabel}`Bool`, or {guilabel}`Python literal` when entering values.

- Use {menuselection}`Edit --> Rename…` to open the {guilabel}`Rename Coordinates and
  Dimensions` dialog. This is a GUI for {meth}`xarray.DataArray.rename` that lets you
  rename coordinates and dimensions.

- Use {menuselection}`Edit --> Swap Dimensions` to open the {guilabel}`Swap Dimensions` dialog.
  Choose a 1D coordinate along each dimension you want to change. For example,
  replace detector pixels with calibrated angles. The dialog and copied code use
  {func}`erlab.analysis.transform.swap_to_coords`. If the angle coordinate is
  missing on Refresh, the previous result stays on screen. Restore the
  calibration or select another coordinate.

- Use {menuselection}`Dask --> Chunk…` to set chunk sizes by dimension.
  {guilabel}`Auto Chunk` lets Dask choose the sizes. {guilabel}`Load Into Memory`
  reads the entire array into memory.

  In the Manager, each action changes the source before ImageTool applies
  the accepted display filter. A stale result keeps its original inputs
  until you refresh it. The Manager records the automatic chunk settings
  for Refresh and {guilabel}`Copy Full Code`. Dask can choose different
  chunk sizes if the shape of the input changes.

  A verified file can stay lazy while you change chunks. If the Manager
  has no reproducible source for a lazy array, it can read the array to
  save an independent copy of the original input.

- Overlay plots of numeric non-dimensional coordinates, such as temperature, on profile
  plots from {menuselection}`View --> Plot Associated Coordinates`. Multi-dimensional
  coordinates are sliced with the active cursor and averaged over binned hidden
  dimensions. Right-click a profile plot and select {guilabel}`Open Associated
  Coordinate`. A one-dimensional coordinate opens directly in a new ImageTool.
  For a coordinate with more dimensions, choose {guilabel}`Displayed Profile`
  to use the current slice and bins. Choose {guilabel}`Full Coordinate` to open
  the entire coordinate, regardless of the cursor, bins, or plot limits.
  Copied Python uses {func}`erlab.analysis.transform.select_coord` to check
  the axes and match the precision of the plotted values.

- Use {menuselection}`View --> Set Cursor Colors by Coordinate…` to color cursors by a
  dimension coordinate or numeric associated coordinate value at each cursor position.

(imagetool-slicing)=

## Slicing and binning

- Drag with the left mouse button to pan. Drag with the right mouse button or use the
  wheel to zoom. Scroll on an individual axis to zoom only that dimension.

- Drag a cursor line to change the slicing position. You can also hold
  {kbd}`Command` on macOS or {kbd}`Ctrl` on other platforms, and then drag on a plot.
  The {menuselection}`View --> Cursor Control` submenu lists keyboard commands for
  moving the active cursor.

- Binning displays the average over the selected bin width. Shaded regions beside the
  cursor lines show the averaged range. Binning does not change the stored data.

- {menuselection}`Edit --> Aggregate…` and {guilabel}`Coarsen` reduce the underlying
  data. Use these operations when the result must contain fewer data points.

For a procedure that synchronizes slices and bins across windows, see
{ref}`how-to-gui-compare-linked-data`.

(imagetool-cursors)=

## Cursor control and context menus

- Hover over any toolbar icon to see a short description of its function.

- Copy the numeric readouts at any time with {kbd}`Ctrl+Shift+C` (cursor values) or
  {kbd}`Ctrl+Alt+C` (cursor indices). ImageTool copies native Python literals so you can
  paste them directly into scripts.

- Right-click the data value readout in the cursor panel to switch it between the data
  value and any currently plotted associated coordinate value at the active cursor.

- Multiple cursors can be added to the image using the {material-regular}`add` button in
  the cursor panel. They can each be dragged independently, and their bin widths can be
  set separately in the binning panel. To switch the active cursor, simply click on it
  or select it from dropdown menu in the cursor panel.

- To move all cursors simultaneously, hold {kbd}`Option` on macOS or {kbd}`Alt` on
  other platforms while you drag a cursor line. On the image, use
  {kbd}`Command+Option` on macOS or {kbd}`Ctrl+Alt` on other platforms.

- Right-click on an image plot or line plot to open a useful context menu. Common
  options include copying the slicing code, locking the aspect ratio on image plots,
  exporting the current selection, and opening tools.

  Choose {guilabel}`New Window` to open the selected data with the current
  filters and color settings. Hold {kbd}`Option` on macOS or {kbd}`Alt` on
  other platforms when you choose {guilabel}`New Window` or
  {guilabel}`Displayed Profile` to crop the result to the visible range.

  In the Manager, these windows keep the selection you made when you opened
  them. Moving the cursor does not change the selection. After the parent
  data changes, use {guilabel}`Refresh` to apply the saved selection to the
  updated data. If an associated coordinate is missing or its dimensions
  have changed, the previous result stays visible. Restore the coordinate
  and refresh again, or open a different coordinate.

  On image plots, the context menu can launch {ref}`goldtool <guide-goldtool>`,
  {ref}`restool <guide-restool>`, {ref}`dtool <guide-dtool>`, {ref}`dntool
  <guide-dntool>`, and {ref}`ftool
  <guide-ftool>`. On line plots, the context menu offers {ref}`ftool <guide-ftool>`.
  Image and line plot context menus can also send the current plot to
  {ref}`Figure Composer <figure-composer>`.

  Tools opened from ImageTool remember the slice or selection that opened them. If that
  ImageTool is updated with compatible data, the tool shows a {guilabel}`Stale` badge
  instead of silently keeping old input. Click the badge inside the tool window to
  update it from the latest compatible data, or enable automatic updates for future
  changes. When ImageTool is open in the manager, ImageTool windows opened from those
  tools can appear as child rows under the tool row; see
  {ref}`imagetool-manager-nested-results` and {ref}`imagetool-manager-refresh`.

  :::{hint}
  Holding {kbd}`Alt` while opening the menu switches many actions to cropped mode, which crops the data to what is currently visible in the plot before performing the action. This is useful for conducting analysis on a specific region.
  :::

- Use {menuselection}`View --> Rotation Guidelines` to add guidelines for azimuthal offsets or
  symmetry operations.

  The guideline center moves together with the cursor. The center and the angle of the
  guidelines feed directly into the {guilabel}`Rotate` dialog and {guilabel}`ktool` for
  fast alignment.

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
- In {menuselection}`Edit --> Select Data…`, choose a method for each dimension.
  ImageTool first selects positions with {meth}`xarray.DataArray.isel`, then
  exact labels or ranges with {meth}`xarray.DataArray.sel`, then points or
  ranges with {meth}`xarray.DataArray.qsel`. For a point, `qsel` selects the
  nearest coordinate. Set {guilabel}`Width` to average over a bin centered
  on the point. A point or bin removes one dimension. Leave two to four
  dimensions in the result.
- {menuselection}`Edit --> Aggregate…` reduces selected dimensions with mean, minimum,
  maximum, or sum. Numeric coordinates that depend on these dimensions always
  use the mean. For example, if you sum the intensity over an energy range,
  the result keeps the mean energy as a coordinate.
- {menuselection}`Edit --> Interpolate…` interpolates with `linear` or `nearest`.
  In {guilabel}`Custom Grid`, set the target coordinate values for a dimension.
  {func}`erlab.analysis.interpolate.interp` keeps these values on Refresh.
  Points outside the new range have missing values.
  In {guilabel}`From ImageTool`, select another ImageTool from the Manager tree.
  Leave all matching coordinates checked to use {meth}`xarray.DataArray.interp_like`,
  or check only the coordinates to match with {meth}`xarray.DataArray.interp`.
  The list shows the input and target point counts and the target coordinate range.
  A result in Manager keeps both input tools as dependencies. Refresh the result
  after an input changes. This mode is available for individual tools in Manager.
- {menuselection}`Edit --> Interpolate Uniform Grid…` sets the number of points
  for each selected dimension. {func}`erlab.analysis.interpolate.interp_uniform`
  spaces these points evenly from the first coordinate to the last. A
  descending axis stays descending. Refresh uses the current endpoints.
- {menuselection}`Edit --> Sort By…` calls {meth}`xarray.DataArray.sortby` with one or
  more coordinate keys. When keys share a dimension, the first selected key
  in the list has priority. Use {guilabel}`Move Up` and {guilabel}`Move Down`
  to change the order. Later keys break ties.
- {menuselection}`Edit --> Leading Edge…` calls
  {func}`erlab.analysis.interpolate.leading_edge` along a selected dimension.
  Set the fraction of the peak intensity. From the peak, {guilabel}`Positive`
  searches toward larger coordinate values and {guilabel}`Negative` searches
  toward smaller values, even if the axis runs in descending order.
- {menuselection}`Edit --> Divide by Coordinate…` calls
  {func}`erlab.analysis.transform.divide_by_coord`. For example, divide a scan
  by the beam current at each point. Choose a real numeric coordinate without
  zeros. The result keeps the name of the scan.
- {menuselection}`Edit --> Coarsen` groups adjacent points into windows with
  {meth}`xarray.DataArray.coarsen`. Select separate functions for the data and
  coordinate values. With `exact`, each window size must divide the dimension
  length evenly. Use `trim` to discard a partial window or `pad` to fill it
  with missing values.
- {menuselection}`Edit --> Squeeze…` removes selected dimensions of size one.
  Leave at least one dimension to display. Select {guilabel}`Drop squeezed coordinates`
  to remove their coordinates. Otherwise, they remain as scalar coordinates.
- {menuselection}`Edit --> Thin` calls {meth}`xarray.DataArray.thin`. Apply one
  factor to all dimensions or set a factor for each selected dimension.
  A factor of 2 keeps every second point, starting with the first.
- {menuselection}`Edit --> Symmetrize --> Mirror…` applies reflection or
  antisymmetrization about a selected coordinate.
- {menuselection}`Edit --> Symmetrize --> Rotational…` applies rotational
  symmetrization. A visible rotation guideline supplies the initial center and fold
  count.
- {menuselection}`Edit --> Crop` selects data between cursors.
  {menuselection}`Edit --> Crop to View` selects the visible coordinate range.
  Both include the endpoints. On a nonuniform axis, ImageTool records
  the corresponding range of indices along the original dimension.
- {menuselection}`Edit --> Shift…` shifts data along one dimension with a scalar or a
  compatible ImageTool in the same Manager. A managed ImageTool source is recorded as
  a second input to the result. The operation uses
  {func}`erlab.analysis.transform.shift`.
- {menuselection}`Edit --> Correct With Edge…` applies a saved fit with
  {func}`erlab.analysis.gold.correct_with_edge`. If ImageTool asks to run
  code in a fit file, approve it only if you trust its source.
  For a single ERLab polynomial edge, the Manager records the fitted
  coefficients. Refresh evaluates the polynomial at the current angles.
  Copy Full Code includes the coefficients, so you can run the correction
  without the fit file. A result that requires a serialized model cannot
  provide this code.
- {menuselection}`View --> Normalize…` applies a reversible display filter with area,
  min-max, and baseline options.
- {menuselection}`View --> Gaussian Filter…` applies a reversible, coordinate-aware
  Gaussian display filter.
- {menuselection}`View --> Boxcar Filter…` averages neighboring samples. Set the
  window size in samples for each selected dimension and choose how to handle
  the edges.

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

:::{list-table}
:header-rows: 1

- - Shortcut
  - Description
- - {kbd}`LMB` Drag
  - Pan
- - {kbd}`RMB` Drag
  - Zoom and scale
- - {kbd}`Ctrl+LMB` Drag
  - Move active cursor
- - {kbd}`Ctrl+Alt+LMB` Drag
  - Move all cursors simultaneously
- - {kbd}`Alt` while dragging a cursor line
  - Move all cursor lines along
:::

Rule of thumb: hold {kbd}`Alt` to apply actions to all cursors. Shortcuts for 'shifting'
a cursor involves the {kbd}`Shift` key.
