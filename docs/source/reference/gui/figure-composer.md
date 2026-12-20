(figure-composer)=

# Figure Composer

(figure-composer-open)=

A Figure Composer recipe pairs a layout with an ordered sequence of
Matplotlib plotting steps. A **source** supplies data to a step. A
**target** is the panel or figure that the step changes. For an example,
see {ref}`how-to-gui-figure-composer`.

(figure-composer-sources)=

## Sources

The {guilabel}`Sources` tab lists the scans, fit results and fit parameters
used by the figure. {guilabel}`Reveal in Manager` selects the original
row. {guilabel}`Refresh` reads the latest data from the open tool.

For example, if you fit a second energy range in ftool, the figure keeps
the earlier peak positions until you refresh the source. Refresh reads
the completed fits without repeating them. Gaps in a parameter plot
can indicate curves with no fit result.

| {guilabel}`Add to Figure…` action | What changes in an existing figure |
| --- | --- |
| {guilabel}`Add New Step` | Add a plot of the selected data to the target panels. |
| {guilabel}`Add Source Only` | Make data available for a later step. The plot stays the same. |
| {guilabel}`Replace Source` | Update every step that uses the selected source. See {ref}`how-to-gui-reuse-figure-recipe`. |

(figure-composer-layout)=

## Layout

Use {guilabel}`Subplots` for a regular grid of panels. Use
{guilabel}`GridSpec` if a panel spans several cells or contains a nested
grid. Drag across the cells to set the extent of a panel.
{guilabel}`Share axes` links the horizontal or vertical scale of selected
panels. See {func}`matplotlib.pyplot.subplots` and
{class}`matplotlib.gridspec.GridSpec`.

(figure-composer-recipe)=

## Recipe steps

The steps run from top to bottom. For example, put a palette before
the lines that use it. {guilabel}`Target` highlights the affected panels.
If a step fails, point to its {guilabel}`Status` to see which input,
panel or plotting call needs attention.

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
{mod}`erlab.plotting`. {guilabel}`Axes Method` and
{guilabel}`Figure Method` apply Matplotlib methods to a panel or the
whole figure. A {guilabel}`Python` step runs user code and can require
{ref}`workspace approval <imagetool-manager-code-trust>`.

Select several steps to edit a shared setting. Copied steps also carry
their sources when both figures are open in the same application process.

(figure-composer-toolbar)=

## Adjusting a panel

The subplot tool in the figure toolbar controls spacing and the layout
engine. The axes tool edits the selected panel. For repeated changes
across figures, use a stylesheet.

(figure-composer-styles)=

(figure-composer-options)=

## Styles and export settings

The stylesheets selected in Settings supply the defaults.
{guilabel}`Override stylesheet` gives an individual setting priority.
If a style file is missing, both the preview and copied code skip it.
Restore the file and reload the list to use it again. See
{ref}`how-to-gui-install-figure-style`.

The {guilabel}`Export` tab sets the resolution, transparency, bounding box
and padding of one figure. {guilabel}`Use Defaults` inherits the workspace
or user setting. See {ref}`how-to-gui-export-figure`.

(figure-composer-reproducibility)=

## Reusing a figure

{ref}`Save the recipe <how-to-gui-preserve-figure-recipe>` with its
sources to edit the figure later. For complete examples, see the
{ref}`plotting gallery <how-to-plotting>`.
