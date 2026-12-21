(guide-goldtool)=

# goldtool

goldtool fits the position of the Fermi edge along the analyzer slit.
Right-click an energy–angle image in ImageTool and choose {guilabel}`goldtool`.
From Python, use {func}`erlab.interactive.goldtool` or the
{ref}`%goldtool magic <interactive-misc-magics>`.

```python
import erlab.interactive as eri

eri.goldtool(gold_reference, data_corr=sample)
```

Supply `data_corr` to apply the correction to another spectrum. For the
procedure in the Manager, see {ref}`how-to-gui-fermi-edge-correction`.

(guide-goldtool-edge-controls)=

## Fermi edge fit controls

The rectangle sets the angular and energy ranges. {guilabel}`Go` fits one
energy distribution curve (EDC) per angle after binning.

| Control | Effect on the fit |
| --- | --- |
| {guilabel}`T (K)` and {guilabel}`Fix T` | Set the reference temperature and choose whether it can vary. |
| {guilabel}`Resolution` | Initial energy resolution in eV, given as the full width at half maximum of the Gaussian. |
| {guilabel}`Step edge` | Use a step broadened by a Gaussian in place of the Fermi–Dirac distribution. Temperature drops out of the model. |
| {guilabel}`Adaptive` | Find an energy range for each EDC inside the rectangle. The full range applies if no falling edge is found. |
| {guilabel}`Bin x` and {guilabel}`Bin y` | Average adjacent angle and energy channels, respectively. |
| {guilabel}`Linear` | Allow the background above the Fermi level to vary linearly with energy. |
| {guilabel}`Method` and {guilabel}`Scale cov` | Choose the minimizer and whether to scale the covariance matrix. |
| {guilabel}`# CPU` | Set the number of parallel workers. |

The {guilabel}`Polynomial` and {guilabel}`Spline` tabs control the model fitted to the
edge centers.

- {guilabel}`Residuals` shows the difference between the fitted model and edge centers.
- {guilabel}`Corrected` shows the corrected spectrum. If you supply `data_corr`, the
  preview shows that spectrum averaged over any additional dimensions.
- {guilabel}`Shift coords` lets the corrected output change its energy coordinate and
  length so that it retains the complete shifted range.
- {guilabel}`Open corrected in ImageTool` applies the model to `data_corr` if supplied,
  or to the gold spectrum. The output keeps all dimensions of the target data.
- {guilabel}`Open edge in ImageTool` evaluates the selected model on the input detector
  coordinates and opens the resulting edge positions. In the Manager, use this
  output as the shift source for another compatible ImageTool.

## Fit and output updates

Both outputs use the same fitted model. After a fit, you can edit the ROI and the
Fermi edge controls for the next fit. The outputs and copied code keep the settings
of the last successful fit until you select {guilabel}`Go` and the new fit completes.

Change the polynomial degree or spline smoothing to fit a new model to the existing
edge centers. This step does not repeat the fits of the individual spectra.
{guilabel}`Shift coords` changes only the correction. In the Manager, opening or
refreshing either output uses the saved model on the target coordinates.

If the source slice changes, the Manager marks the fit and its outputs as
{guilabel}`Stale`. Enable {guilabel}`Refit after update` to repeat the fit
after a compatible input update.
