(how-to-gui-fermi-edge-correction)=

# Fermi edge correction

The measured position of the Fermi edge can vary along the analyzer slit.
{ref}`guide-goldtool` fits this variation in a metallic reference so you
can correct the energy scale of a sample measured with the same analyzer
settings.

Use a reference measured with the same lens mode, pass energy, and slit as
the sample. The detector angles must match in the two measurements. For
a different angular grid, see {doc}`../python/fermi-edge-correction`.

## Fitting a Fermi edge from a reference measurement

1. Open the reference in ImageTool Manager. Right-click the image of
   intensity versus energy and emission angle and choose {guilabel}`goldtool`.
2. Drag the rectangle around the Fermi edge. Include both sides of the
   intensity drop at each angle.
3. Enter the reference temperature in {guilabel}`T (K)`. Set
   {guilabel}`Resolution` to the estimated Gaussian energy resolution
   (full width at half maximum) in eV.
4. Select {guilabel}`Go` to fit one energy distribution curve (EDC) at
   each angle with {func}`erlab.analysis.gold.edge`. Use {guilabel}`Polynomial`
   or {guilabel}`Spline` to fit a smooth curve through the edge positions.

Turn on {guilabel}`Corrected`. The Fermi edge should lie at $E-E_F=0$
across the angular range you plan to use. If curvature remains, use
{guilabel}`Residuals` to see where the model deviates from the edge positions.
To use this edge to correct another measurement, see
{ref}`how-to-gui-fit-fermi-edge-reuse`.

(how-to-gui-fit-fermi-edge-reuse)=

## Correction of another measurement

1. On the tab with the fitted model, choose {guilabel}`Open edge in ImageTool`.
   The new window contains one edge energy per detector angle.
2. In the sample's ImageTool, choose {menuselection}`Edit --> Shift…` and
   set {guilabel}`Dimension` to `eV`.
3. Set {guilabel}`Shift Source` to {guilabel}`Existing ImageTool` and select
   the edge. Keep {guilabel}`Negate shift` on to subtract the fitted edge energy.
4. Select {guilabel}`Shift coordinates` to retain the full shifted energy
   range. Choose {guilabel}`Open Child Window` to keep the original spectrum
   available for comparison.

The corrected spectrum depends on both the sample and the fitted edge.
If you refit the reference, update the edge before refreshing the
corrected spectrum.
