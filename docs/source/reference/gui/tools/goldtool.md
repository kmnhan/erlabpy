(guide-goldtool)=

# goldtool

Interactive tool for obtaining the shape of the Fermi edge from data such as a gold
reference spectrum.

`goldtool` can be started with {func}`erlab.interactive.goldtool`:

```python
import erlab.interactive as eri

eri.goldtool(data)
```

Supply `data_corr` to apply the correction to another spectrum.

It can also be opened from the right-click context menu of any image plot in ImageTool.

Use the `%goldtool` magic (see {ref}`interactive-misc-magics`) to launch it directly from IPython.

When `goldtool` is opened from an ImageTool in the manager, it remembers the selected
spectrum or slice that opened it. If that ImageTool changes, the manager can mark the
tool and its edge and corrected outputs as {guilabel}`Stale`. Enable
{guilabel}`Refit after update` when you want the edge fit to rerun automatically
after compatible updates.

(guide-goldtool-edge-controls)=

## Fermi edge fit controls

The region of interest (ROI) defines the range of detector angles and the outer
energy range. {guilabel}`Go` fits one energy distribution curve (EDC) per angle
after binning.

- {guilabel}`T (K)` sets the sample temperature. {guilabel}`Fix T` controls whether the
  parameter is fixed in the fitting process.
- {guilabel}`Resolution` sets the initial Gaussian energy resolution in eV, given
  as the full width at half maximum.
- {guilabel}`Step edge` uses a Gaussian-broadened step instead of the Fermi-Dirac
  model. It disables {guilabel}`Fix T`.
- {guilabel}`Adaptive` estimates a separate energy range for each EDC inside the outer
  ROI range. An EDC uses the complete outer range if no valid falling edge is found.
- {guilabel}`Bin x` and {guilabel}`Bin y` average adjacent detector and energy points
  before the fit.
- {guilabel}`Linear` includes a linear background above the Fermi level.
- {guilabel}`Method` selects the lmfit minimizer. {guilabel}`Scale cov` controls
  covariance scaling.
- {guilabel}`# CPU` sets the number of parallel workers.

The {guilabel}`Polynomial` and {guilabel}`Spline` tabs control the model fitted to the
edge centers:

- {guilabel}`Residuals` shows the difference between the fitted model and edge centers.
- {guilabel}`Corrected` shows the corrected spectrum. If you supply `data_corr`, the
  preview shows that spectrum averaged over any additional dimensions.
- {guilabel}`Shift coords` lets the corrected output change its energy coordinate and
  length so that it retains the complete shifted range.
- {guilabel}`Open corrected in ImageTool` applies the model to `data_corr` if supplied,
  or to the gold spectrum. The output keeps all dimensions of the target data.
- {guilabel}`Open edge in ImageTool` evaluates the selected model on the input detector
  coordinates and opens the resulting edge positions. In Manager, this output can be
  used as the shift source for another compatible ImageTool.

## Fit and output updates

Both outputs use the same fitted model. After a fit, you can edit the ROI and the
Fermi edge controls for the next fit. The outputs and copied code keep the settings
of the last successful fit until you select {guilabel}`Go` and the new fit completes.

Change the polynomial degree or spline smoothing to fit a new model to the existing
edge centers. This step does not repeat the fits of the individual spectra.
{guilabel}`Shift coords` changes only the correction. In Manager, opening or
refreshing either output uses the saved model on the target coordinates.

See {ref}`how-to-gui-fermi-edge-correction` for more information on using the Fermi edge
fit controls and the corrected output.
