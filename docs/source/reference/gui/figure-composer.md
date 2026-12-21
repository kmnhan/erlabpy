(figure-composer)=

# Figure Composer

A Figure Composer *recipe* combines a layout with an ordered sequence of
Matplotlib plotting steps. A *source* supplies data to a step. A *target*
is the panel or figure that the step changes.

(figure-composer-open)=

For creating a figure and managing sources, see {ref}`how-to-gui-figure-composer`.
For complete Python and Figure Composer examples, see the
{ref}`plotting gallery <how-to-plotting>`.

(figure-composer-sources)=

## Sources

The {guilabel}`Sources` tab lists the arrays, fit results, and fit
parameters stored with the figure. Drag rows from the Manager or choose
{guilabel}`Add…` to add sources. {guilabel}`Reveal in Manager` selects
the original row.

The figure keeps its saved values until you use {guilabel}`Refresh` to
read new data from the selected tools. For a parameter plot, this reads
the completed fits and their standard errors without repeating the fits.
Curves without results appear as gaps.

| {guilabel}`Add to Figure…` action | What changes in an existing figure |
| --- | --- |
| {guilabel}`Add New Step` | Add a plot of the selected data to the target panels. |
| {guilabel}`Add Source Only` | Make data available for a later step. The plot stays the same. |
| {guilabel}`Replace Source` | Update every step that uses the selected source. See {ref}`how-to-gui-reuse-figure-recipe`. |

(figure-composer-layout)=

## Layout

The {guilabel}`Layout` tab sets the figure size, resolution, and panel
arrangement. Use {guilabel}`Subplots` for a regular grid of panels
({func}`matplotlib.pyplot.subplots`). Use {guilabel}`GridSpec` if a
panel spans several cells or contains a nested grid
({class}`matplotlib.gridspec.GridSpec`).

Drag across cells to create a panel or nested grid. Open a nested grid
to edit it and use the path above the grid to return to its parent.
{guilabel}`Share axes` links the horizontal or vertical scale of selected
panels.

(figure-composer-recipe)=

## Recipe steps

The steps in {guilabel}`Recipe` run from top to bottom. Place
{guilabel}`Set Palette` before the lines that use its color cycle.
{guilabel}`Target` highlights the affected panels. If a step fails,
point to its {guilabel}`Status` to see which input, panel, or plotting
call needs attention.

| Plot | Step and corresponding Python call |
| --- | --- |
| A cut or constant-energy map | {guilabel}`Image Plot` uses {func}`erlab.plotting.plot_array`. |
| Several energies or cuts on separate panels | {guilabel}`Slice Plot` uses {func}`erlab.plotting.plot_slices`. |
| A profile or stack of energy or momentum distribution curves | {guilabel}`Line/Profile` takes one-dimensional data or extracts profiles from a scan. |
| Data, fit and confidence band | {guilabel}`Fit plot` uses {func}`erlab.plotting.plot_fit`. Measurement error bars describe uncertainty in the data. |
| Peak positions, widths or other fitted parameters | {guilabel}`Fit parameters` shows the values and their standard errors. |
| Brillouin zone boundaries | {guilabel}`BZ Overlay` uses {func}`erlab.plotting.plot_in_plane_bz` or {func}`erlab.plotting.plot_out_of_plane_bz`. |
| Contours of constant photon energy on a $k_\parallel$–$k_z$ map | {guilabel}`Photon Energy Overlay` uses {meth}`xarray.DataArray.kspace.hv_to_kz`. |

{guilabel}`ERLab Method` includes annotations and colorbars from
{mod}`erlab.plotting` and {func}`erlab.plotting.plot_core_levels` for
core-level energies. {guilabel}`Axes Method` and
{guilabel}`Figure Method` apply Matplotlib methods to a panel or the
whole figure. A {guilabel}`Python` step runs user code and can require
{ref}`workspace approval <imagetool-manager-code-trust>`.

### Editing steps

Select a step to edit its arguments or several steps to change a shared
setting. Drag rows to reorder them. Clear the box beside a step to skip
it without deleting it.

You can copy or cut steps and paste them into a different figure.
If both figures are open in the same application process, the steps
bring their data sources with them.

(figure-composer-toolbar)=

## Toolbar controls

Use the toolbar in the figure window to change the plot. The subplot configuration
button edits subplot spacing and the layout engine. The axes customization button edits
the selected axes.

(figure-composer-reproducibility)=

For preserving a figure recipe, see {ref}`how-to-gui-preserve-figure-recipe`.

(figure-composer-options)=

For export procedures, see {ref}`how-to-gui-export-figure`.

(figure-composer-styles)=

## Styles and export settings

Figure Composer applies the Matplotlib stylesheets selected in the shared Settings
window. These styles control new figure defaults and the appearance of figure elements.
An enabled {guilabel}`Override stylesheet` setting takes precedence over the stylesheet
value for the corresponding option.

The {guilabel}`Export` tab controls DPI, transparency, bounding box, and padding for one
figure. {guilabel}`Use Defaults` inherits the current workspace or user setting.

Custom `*.mplstyle` files are discovered from the Figure Composer stylesheet folder.
If a style file is missing, the preview and copied code skip it. The style
name stays in Settings. Restore the file and reload the list to use it
again. See {ref}`how-to-gui-install-figure-style`.
