# Curve fitting

To trace a dispersing band, take a series of momentum distribution curves
(MDCs) through an energy–momentum cut. Each MDC gives the photoemission
intensity as a function of momentum at one energy. Fitting the peak centers
gives an estimate of the band dispersion over the range where the peaks
are resolved.

If you want the line shape as a function of energy at fixed momentum, fit
energy distribution curves (EDCs) instead. Near the Fermi level the occupation
cutoff can affect an EDC. For a metallic reference, use
{doc}`fermi-edge-correction`.

(how-to-gui-fit-data)=

## Starting with one peak

In ImageTool, right-click the energy–momentum image and choose
{guilabel}`ftool`. Check the axis labels. For an MDC, momentum must run
horizontally. Use {guilabel}`Transpose` if necessary. Move the yellow line
to an energy where the band gives a well separated peak. The fit panel
shows the curve at that energy.

On the {guilabel}`Setup` tab, try a single Voigt peak in
{class}`MultiPeakModel <erlab.analysis.fit.models.MultiPeakModel>` with a
constant background. Leave {guilabel}`Fermi-Dirac` off for an MDC. Drag
the dashed bounds to include both flanks of the peak and enough background
to constrain the baseline.

On the {guilabel}`Fit` tab, use {guilabel}`Guess` if the model supports it.
Check the initial peak position and width against the data, then select
{guilabel}`Fit`. Inspect the residuals. A shoulder on the same side of the
peak in several adjacent curves can indicate an unresolved second band.
Check the original image before adding a peak.

(how-to-gui-fit-stack-with-ftool)=

## Following the band in energy

Set {guilabel}`Y range` to an energy interval where you can follow the band.
{guilabel}`X range` sets the momentum interval for each fit. Start from the
curve you just checked and choose a {guilabel}`Fill mode`.

| How the peak changes | Starting values for the next curve |
| --- | --- |
| The peak moves slowly. | {guilabel}`Previous` uses the preceding fit. |
| The center shifts steadily between curves. | {guilabel}`Extrapolate` estimates the next parameters from the last two. |
| You have set initial values for individual curves. | {guilabel}`None` keeps those values. |

Run {guilabel}`Fit ⤒` or {guilabel}`Fit ⤓` toward one end of the interval.
Return to the starting curve to fit in the other direction.

Select the peak center in the parameter plot. If it jumps, select that energy
with the yellow line and compare the fit with the neighboring curves.
Two peaks may have exchanged labels. When the peak disappears into the
background, stop the trace there even if the optimizer still converges.

The fitted MDC centers give momentum as a function of energy, $k(E)$.
To fit this curve, right-click the parameter plot and choose
{guilabel}`Open parameter values in ftool`. This fit uses the standard errors
of the fitted parameters. Points with missing, zero or negative standard
errors are omitted. Check which energies remain.

(how-to-gui-plot-fit)=

## Plotting the peak and its dispersion

Right-click the fit plot and choose {guilabel}`Add Fit to Figure` to show
a representative MDC with the fitted line. In Figure Composer, the
{guilabel}`Fit plot` step controls the markers, components, error bars and
confidence bands.

To show how the peak moves, right-click the parameter plot and choose
{guilabel}`Add parameter plot to Figure…`. After refitting a range, refresh
the source in the figure's {guilabel}`Sources` tab. Check the selected
parameter and the energy interval before exporting the figure.

(how-to-gui-weighted-fit)=

## Using measured uncertainties

If you have an absolute standard uncertainty for each intensity, open the
intensities and uncertainties as separate rows in the Manager. Select both,
right-click and choose {guilabel}`Open in ftool…`. Check which row is
{guilabel}`Data` and which is {guilabel}`Standard uncertainty`.

Supply one standard deviation in intensity units. ftool uses its reciprocal
as the weight. The uncertainty must be finite and positive wherever the
intensity is finite. Shared coordinates must match. For example, one
uncertainty per momentum point can apply to every energy if the momentum
coordinates agree.

(how-to-gui-reuse-fit-setup)=

## Fitting a second scan

Open the next scan in another ftool in the same Manager. In the first
window, select a representative curve. In the new window, choose
{menuselection}`File --> Import fit setup…` and select the first window.

The new scan keeps its own fit range and weighting. The model, parameters,
bounds and constraints apply to all its curves. Parameters tied to a
coordinate take their values from the new scan. Check one fit before
starting the sequence. Later changes in the first window leave the copy
unchanged.

(how-to-gui-reopen-saved-fit)=

## Returning to a fit

Choose {guilabel}`Save fit` to keep the model and fitted data over the fit
range. To reopen the result in Python, pass the dataset from
{func}`xarray_lmfit.load_fit` to {func}`erlab.interactive.ftool`.

```python
import erlab.interactive as eri
from xarray_lmfit import load_fit

fit_result = load_fit("fit-result.h5")
eri.ftool(fit_result)
```

For a sequence, all saved curves must have the same model definition. To keep
the full scan, fit settings, outputs and figures together,
{ref}`save a Manager workspace <how-to-gui-save-manager-workspace>`.
