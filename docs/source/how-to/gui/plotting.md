# Figure creation and reuse

In {doc}`Figure Composer <../../reference/gui/figure-composer>`, a recipe
stores the plotting steps for a figure. For worked examples, see the
{ref}`plotting gallery <how-to-plotting>`.

(how-to-gui-figure-composer)=

## Creating and exporting a reusable figure

1. In the Manager, select the ImageTool rows to plot. Right-click the
   selection and choose {guilabel}`Add to Figure…`.
2. If another figure is open, set {guilabel}`Action` to {guilabel}`New Figure`.
3. In Figure Composer, arrange the panels in {guilabel}`Layout`. In
   {guilabel}`Recipe`, assign each plotting step to its axes and source.

(how-to-gui-export-figure)=

### Exporting the figure

Set the output DPI, transparency, bounding box, and padding in the {guilabel}`Export`
tab. Choose {guilabel}`Export` to save the rendered figure.

(how-to-gui-preserve-figure-recipe)=

### Preserving the figure recipe

Save the Manager workspace to preserve the figure, recipe, and sources together. Use
{guilabel}`Copy Code` when the source data already exists as Python variables. Use
{guilabel}`Copy Full Code` in the Manager when the copied code must also recreate the
recorded analysis inputs and operations.

Use {ref}`how-to-gui-reuse-figure-recipe` when the same layout and plotting operations
must be applied to another dataset. Use {ref}`how-to-plotting-figure-styles` for a
custom Matplotlib stylesheet.

(how-to-gui-start-empty-figure)=

## Creating a figure before all source data is available

1. In the Manager, choose {menuselection}`File --> New Empty Figure`.
2. Set up the panels in {guilabel}`Layout`.
3. Drag rows from the Manager to {guilabel}`Sources` or choose
   {guilabel}`Add…`. Assign each source to its steps in {guilabel}`Recipe`.

To add a completed fit, select its ftool row and add a {guilabel}`Fit plot`
step. See {ref}`how-to-gui-plot-fit`.

(how-to-gui-reuse-figure-recipe)=

(how-to-gui-replace-figure-sources)=

## Reusing a figure recipe with other data

1. Open the figure and the replacement data in the same Manager.
2. Right-click the replacement ImageTool row and choose
   {guilabel}`Add to Figure…`.
3. Set {guilabel}`Action` to {guilabel}`Replace Source`. If several figures
   are open, choose the target figure. Select the source to replace.

Every step that uses that source now uses the new data. If the coordinate
range changed, check any fixed axis limits in the recipe.

(how-to-gui-install-figure-style)=

## Installing a custom stylesheet

1. In Settings, select {guilabel}`Figure Composer`. Under
   {guilabel}`Stylesheets`, choose {guilabel}`Open Folder`.
2. Copy the `.mplstyle` file into that folder and choose {guilabel}`Reload`.
3. Select the style name without the `.mplstyle` suffix and choose
   {guilabel}`Add`.

If a setting differs from the file, check the
{ref}`style overrides <figure-composer-styles>`.
