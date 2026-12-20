# Figure creation and reuse

Suppose you have energy–momentum cuts through the same band at two
temperatures. You want the same momentum range, energy range and color
scale in both panels. Start with one cut and check the scale before you
add the second.

(how-to-gui-figure-composer)=

## Comparing two cuts

In the Manager, right-click the first cut and choose
{guilabel}`Add to Figure…`. Choose {guilabel}`New Figure` if you already
have a figure open. In Figure Composer, set {guilabel}`Layout` to one row
of two panels. In {guilabel}`Recipe`, check that the image uses the first
panel.

Now choose {guilabel}`Add to Figure…` on the second cut. Choose
{guilabel}`Add New Step` and select the second panel. The
{guilabel}`Sources` tab should list both cuts. The small diagrams in
{guilabel}`Recipe` show which panel each step affects.

Compare the axes and the energy of the Fermi level. Check the color limits
on both images. A common color scale lets you compare intensities only
if the scans have comparable normalization. For example, check the
acquisition times before interpreting a change in spectral weight.

(how-to-gui-export-figure)=

### Exporting the comparison

Use the {guilabel}`Export` tab to set the resolution and margins. Check
the saved figure at its final size. Make sure both temperature labels
are legible and the colorbar fits inside the page.

(how-to-gui-preserve-figure-recipe)=

### Keeping the figure editable

{ref}`Save the workspace <how-to-gui-save-manager-workspace>` to keep the
figure, its sources and the plotting steps together. For a notebook,
choose {guilabel}`Copy Code` if you already have both arrays. Choose
{guilabel}`Copy Full Code` in the Manager to include the recorded analysis
that produced them. See the {ref}`plotting gallery <how-to-plotting>` for
more examples.

(how-to-gui-reuse-figure-recipe)=

(how-to-gui-replace-figure-sources)=

## Substituting a third temperature

Save a copy of the workspace first if you want to keep the original
comparison. Right-click the new cut in the Manager, choose
{guilabel}`Add to Figure…` and set {guilabel}`Action` to
{guilabel}`Replace Source`. Select the source for the second temperature.

Every step using that source now uses the new cut. Check the temperature
label and look for cropped bands if the new scan spans a wider range.

(how-to-gui-start-empty-figure)=

## Starting with a layout

If you are waiting for the next scan, choose
{menuselection}`File --> New Empty Figure` in the Manager. Set up the
panels, then drag the available rows into the {guilabel}`Sources` tab.
A completed ftool fit can supply a {guilabel}`Fit plot` step. See
{ref}`how-to-gui-plot-fit`.

(how-to-gui-install-figure-style)=

## Using a lab stylesheet

In Settings, open {guilabel}`Figure Composer` and choose
{guilabel}`Open Folder` under {guilabel}`Stylesheets`. Copy the
`.mplstyle` file there. Choose {guilabel}`Reload` and add the style by
name, without the suffix. Refresh the figure. If a setting still differs
from the file, check the {ref}`style overrides <figure-composer-styles>`.
