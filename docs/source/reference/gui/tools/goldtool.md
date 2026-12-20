(guide-goldtool)=

# goldtool

{func}`erlab.interactive.goldtool` fits the Fermi edge of a metallic reference as
a function of detector angle. Open it from the image's context menu in ImageTool,
with {ref}`%goldtool <interactive-misc-magics>`, or from Python.

```python
import erlab.interactive as eri

eri.goldtool(gold_reference, data_corr=sample)
```

For a worked example, see {ref}`how-to-gui-fermi-edge-correction`.

(guide-goldtool-edge-controls)=

## Fitting the energy distribution curves

The rectangle sets the angular and energy ranges. {guilabel}`Go` fits one
energy distribution curve (EDC) per angle after binning.

| Control | Effect on the fit |
| --- | --- |
| {guilabel}`T (K)` and {guilabel}`Fix T` | Set the reference temperature and choose whether it can vary. |
| {guilabel}`Resolution` | Initial Gaussian full width at half maximum in eV. |
| {guilabel}`Step edge` | Use a Gaussian broadened step in place of the Fermi–Dirac distribution. Temperature drops out of the model. |
| {guilabel}`Adaptive` | Find an energy range for each EDC inside the rectangle. The full range applies if no falling edge is found. |
| {guilabel}`Bin x` and {guilabel}`Bin y` | Average adjacent angle and energy channels, respectively. |
| {guilabel}`Linear` | Allow the background above the Fermi level to vary linearly with energy. |
| {guilabel}`Method` and {guilabel}`Scale cov` | Choose the minimizer and whether to scale the covariance matrix. |
| {guilabel}`# CPU` | Set the number of parallel workers. |

## Edge model and outputs

The {guilabel}`Polynomial` and {guilabel}`Spline` tabs fit a curve through the
edge positions. Changing the polynomial degree or spline smoothing reuses the
EDC fits. {guilabel}`Residuals` shows deviations from the curve.

- {guilabel}`Open edge in ImageTool` gives the fitted edge energies on the
  reference angle grid.
- {guilabel}`Open corrected in ImageTool` shifts `data_corr` if supplied, or
  the reference otherwise. The {guilabel}`Corrected` preview averages over
  extra dimensions. The output retains them. {guilabel}`Shift coords` extends
  the energy grid as needed to retain the shifted spectra.

Outputs and copied code use the last successful fit. After changing the
rectangle or EDC settings, select {guilabel}`Go` again. In the Manager,
{guilabel}`Refit after update` repeats the fit when the input slice updates.
