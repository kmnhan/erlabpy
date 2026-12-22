# Curve fitting

Use these guides to fit curves and inspect saved fits in the GUI. ERLabPy uses
[lmfit](https://lmfit.github.io/lmfit-py/) for models, parameters, and optimization.
Use the lmfit documentation for general curve-fitting concepts.

For measured-reference fitting and Fermi edge correction with goldtool, see
{doc}`fermi-edge-correction`.

(how-to-gui-fit-data)=

## Fitting one curve

1. Open the curve in ftool. See {ref}`guide-ftool` for the available entry points.
2. Choose a model on the {guilabel}`Setup` tab. Set {guilabel}`X range` or
   drag the dashed lines to define the fit interval.
3. On the {guilabel}`Fit` tab, set the initial parameter values and bounds.
   Use {guilabel}`Guess` if the model can estimate them from the data.
4. Select {guilabel}`Fit`. Compare the fitted curve with the data. A peak
   in the residuals can indicate a feature the model misses.

If the fit reaches {guilabel}`Max nfev`, increase the limit only after checking the
model and initial parameters. Use {guilabel}`Fit ×20` when repeated optimization from
the previous result is appropriate for the model. Do not treat convergence alone as a
physically valid fit.

Use {guilabel}`Copy code` to reproduce the fit in Python. Use {guilabel}`Save fit` to
store the result with {func}`xarray_lmfit.save_fit`.

Use {ref}`how-to-gui-fit-stack-with-ftool` for a stack of curves and
{ref}`how-to-gui-reopen-saved-fit` to continue work from a saved result.

(how-to-gui-reuse-fit-setup)=

## Reusing a fit setup on new data

1. Open the source and destination in the same Manager. For a two-dimensional
   source, select the curve whose settings you want to reuse.
2. In the destination ftool, choose {menuselection}`File --> Import fit setup…`
   and select the source ftool.

The import copies the source model, current parameter values, bounds, fixed or free
settings, expressions, and coordinate bindings. A completed source fit is not required.
In a two-dimensional destination, the setup applies to all curves. Each parameter that
follows a coordinate reads the matching coordinate in the destination data, separately
for each curve. If a required coordinate is missing or incompatible, correct the source
binding or the destination coordinates before importing.

A source ftool restored from a workspace can remain closed. Import reads its saved
settings without loading its data or fit results.

The destination keeps its fit range and weighting. Later source edits do not change
the imported setup. Use {guilabel}`Edit` → {guilabel}`Undo` to reverse an import.

(how-to-gui-plot-fit)=

## Adding a completed fit to a figure

1. Right-click the main fit plot and choose {guilabel}`Add Fit to Figure`.
2. In Manager, choose a new figure or select an existing figure and target axes.
3. Select the {guilabel}`Fit plot` step in Figure Composer to set the data markers,
   fit line, measurement error bars, and confidence band.

Weighted fits include error bar color, width, cap, and spacing controls. In
{guilabel}`Components`, select a component to edit its line and confidence-band
styles, including separate legend labels. Use {guilabel}`Line kwargs` or
{guilabel}`Extra kwargs` for other Matplotlib properties. The adjacent {guilabel}`Docs`
button opens the relevant Matplotlib reference.

(how-to-gui-weighted-fit)=

## Fitting with standard uncertainties

Use absolute standard uncertainties in the same units as the measured
intensities. ftool uses these values for the error bars and their
reciprocals for the fit weights.

1. Select the data and uncertainty rows in the Manager. Right-click
   either row and choose {guilabel}`Open in ftool…`.
2. Check the {guilabel}`Data` and {guilabel}`Standard uncertainty` assignments.
   Choose {guilabel}`Swap` if they are reversed.
3. Select {guilabel}`OK`. Set up the model and fit the data as in
   {ref}`how-to-gui-fit-data`.

The uncertainty array can omit dimensions that share the same uncertainties.
Coordinates on the remaining dimensions must match the data. Uncertainties
must be finite and positive wherever the data are finite.

(how-to-gui-fit-stack-with-ftool)=

## Fitting a stack of curves

ftool fits along the horizontal axis. For an energy–momentum cut, use
{guilabel}`Transpose` to choose which curves to fit.

| To fit | Horizontal axis | Each curve is taken at |
| --- | --- | --- |
| Energy distribution curves (EDCs) | Energy | Fixed momentum |
| Momentum distribution curves (MDCs) | Momentum | Fixed energy |

1. Right-click the image in ImageTool and choose {guilabel}`ftool`.
   Orient the image as shown in the table.
2. Set {guilabel}`X range` to the fit interval within each curve.
   {guilabel}`Y range` selects the curves to fit.
3. Use {guilabel}`Index` or the yellow cursor to select a representative
   curve. Set up the model and {ref}`fit that curve <how-to-gui-fit-data>`
   first.
4. Choose a {guilabel}`Fill mode`. Use {guilabel}`Previous` when the
   parameters change slowly, {guilabel}`Extrapolate` when they follow
   a steady trend, or {guilabel}`None` to keep individual starting values.
5. Select {guilabel}`Fit ⤒` to fit toward the upper bound of the Y range
   or {guilabel}`Fit ⤓` for the lower bound. Return to your starting
   curve to fit in the other direction.

If you save a Manager workspace during a fit, it keeps the results from
before you started that run. Save again after ftool finishes the selected
curves to keep the new results.

If a fitted parameter jumps, select that curve and compare the fit with
its neighbors. In a fit with several peaks, two peaks can exchange labels.

To fit selected parameter values with their standard errors, right-click the parameter
plot and choose {guilabel}`Open parameter values in ftool`. This action omits points
without a finite, positive standard error. If no valid points remain, `ftool` does not
open.

When ftool is managed, parameter values opened in ImageTool appear as children of ftool.

To plot the selected parameter in Figure Composer, right-click the plot and choose
{guilabel}`Add parameter plot to Figure…`. The figure stores the parameter values and
standard errors directly from ftool. Use {guilabel}`Refresh` in the composer's
{guilabel}`Sources` tab to capture completed fits in ftool's current scan range.
The step keeps its selected parameter when the fit range or model changes, as long as
the updated results contain that parameter name.

For a one-dimensional fit, add its {guilabel}`Fit parameters` source from the
composer's {guilabel}`Sources` tab. Use a {guilabel}`Fit parameters` step to select
the parameter to plot.

(how-to-gui-reopen-saved-fit)=

## Reopening a saved fit

Load the saved fit dataset and pass it directly to ftool:

```python
import erlab.interactive as eri
from xarray_lmfit import load_fit

fit_result = load_fit("fit-result.h5")
eri.ftool(fit_result)
```

For a two-dimensional fit, every saved curve must use the same model definition.

The saved data is limited to the fit range stored in the result. Use a Manager workspace
instead when the full source data, ftool state, fit result, and child ImageTools must be
restored together.
