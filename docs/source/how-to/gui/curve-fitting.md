# Curve fitting

Use {ref}`guide-ftool` to fit a single curve or a series of curves with
[lmfit](https://lmfit.github.io/lmfit-py/). For Fermi edge measurements
on a metallic reference, see {doc}`fermi-edge-correction`.

(how-to-gui-fit-data)=

## Fitting one curve

1. Right-click a line plot in ImageTool and choose {guilabel}`ftool`.
2. Choose a model on the {guilabel}`Setup` tab. Set {guilabel}`X range` or
   drag the dashed lines to define the fit interval.
3. On the {guilabel}`Fit` tab, set the initial parameter values and bounds.
   Use {guilabel}`Guess` if the model can estimate them from the data.
4. Select {guilabel}`Fit`. Compare the fitted curve with the data. A peak
   in the residuals can indicate a feature the model misses.

If the fit reaches {guilabel}`Max nfev`, check the model and initial values
before increasing the limit on function evaluations.

Use {guilabel}`Copy code` to reproduce the fit in Python. Use {guilabel}`Save fit` to
store the result with {func}`xarray_lmfit.save_fit`.

(how-to-gui-reuse-fit-setup)=

## Reusing a fit setup on new data

1. Open the source and destination in the same Manager. For a two-dimensional
   source, select the curve whose settings you want to reuse.
2. In the destination ftool, choose {menuselection}`File --> Import fit setup…`
   and select the source ftool.

The import copies the model, parameter values, bounds, fixed or free settings,
expressions, and coordinate bindings. You can import a setup before fitting.
A source restored from a workspace can stay closed.

In a two-dimensional destination, the setup applies to all curves.
Parameters tied to a coordinate take their values from each destination
curve. The destination keeps its own fit range and weighting. Later edits
in the source leave the copy unchanged. Use {menuselection}`Edit --> Undo`
to reverse the import.

(how-to-gui-plot-fit)=

## Adding a completed fit to a figure

1. Right-click the main fit plot and choose {guilabel}`Add Fit to Figure`.
2. In the Manager, choose a new figure or select an existing figure and target axes.
3. Select the {guilabel}`Fit plot` step in Figure Composer to set the data markers,
   fit line, measurement error bars, and confidence band.

In {guilabel}`Components`, select a component to set its line style,
confidence band, and legend label. Use {guilabel}`Line kwargs` or
{guilabel}`Extra kwargs` for other Matplotlib properties.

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

If a fitted parameter jumps, select that curve and compare the fit with
its neighbors. In a fit with several peaks, two peaks can exchange labels.

In the Manager, right-click the parameter plot to use the results.

- {guilabel}`Open parameter values in ftool` fits the values using their
  standard errors. It omits points without a finite, positive standard error.
- {guilabel}`Add parameter plot to Figure…` adds the selected parameter
  and its standard errors to Figure Composer. Use {guilabel}`Refresh`
  in {guilabel}`Sources` to capture new fits in the current scan range.

For a single curve, add the {guilabel}`Fit parameters` source from the
composer's {guilabel}`Sources` tab and select the parameter in a
{guilabel}`Fit parameters` step.

(how-to-gui-reopen-saved-fit)=

## Reopening a saved fit

Open a result saved with {guilabel}`Save fit` by passing the dataset from
{func}`xarray_lmfit.load_fit` to {func}`erlab.interactive.ftool`.

```python
import erlab.interactive as eri
from xarray_lmfit import load_fit

fit_result = load_fit("fit-result.h5")
eri.ftool(fit_result)
```

For a series, all saved curves must use the same model definition.
The saved data cover only the fit range. To keep the full data, fit
settings, and child windows together, {ref}`save a Manager workspace
<how-to-gui-save-manager-workspace>`.
