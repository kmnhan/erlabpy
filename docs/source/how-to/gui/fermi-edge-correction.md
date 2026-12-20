(how-to-gui-fermi-edge-correction)=

# Fermi edge correction

A gold reference can show a curved Fermi edge across the analyzer slit. If you use
one energy offset for the whole image, part of that curvature will appear in the
sample's band dispersion. Fit the edge as a function of emission angle on the
reference, then subtract the fitted energy from each spectrum at the same angle.

Use a reference measured with the same lens mode, pass energy and slit as the
sample. Check that the detector angles match in the two scans.

## Fitting the reference

Open the gold scan in ImageTool Manager. In the image of intensity versus energy
and emission angle, right-click and choose {guilabel}`goldtool`. Drag the rectangle
around the Fermi edge. Include enough of the occupied states and the background
above the Fermi level to see both sides of the intensity drop.

Enter the reference temperature in {guilabel}`T (K)`. For {guilabel}`Resolution`,
use the full width at half maximum of the instrumental broadening in eV. For
example, enter `0.020` for 20 meV. Select {guilabel}`Go` to fit the energy
distribution curve (EDC) at each angle.

## Checking the correction

Start with a low degree on the {guilabel}`Polynomial` tab. The curve should follow
the trend in the fitted edge positions. Turn on {guilabel}`Residuals`. A smooth
arc in the residuals means that some curvature remains. If only a few points
deviate, inspect those EDCs and the fit range before increasing the degree.

Use {guilabel}`Corrected` to check the gold spectrum. The edge should now lie at
$E-E_F=0$ across the angular range you plan to use. If the reference has little
intensity near one end of the slit, restrict the correction to the range where
you can determine the edge.

(how-to-gui-fit-fermi-edge-reuse)=

## Applying the correction to the sample

Choose {guilabel}`Open edge in ImageTool` on the tab with the fit you want.
The new window contains one edge energy per angle. Keep it open and switch to
the sample.

1. Choose {menuselection}`Edit --> Shift…` and set {guilabel}`Dimension` to `eV`.
2. Under {guilabel}`Shift Source`, choose {guilabel}`Existing ImageTool` and
   select the edge you just opened. Keep {guilabel}`Negate shift` on. For
   example, a reference edge at $+8$ meV requires a shift of $-8$ meV.
3. Turn on {guilabel}`Shift coordinates` to retain the full energy range.
   Choose {guilabel}`Open Child Window` so you can compare the result with the
   original spectrum.

The corrected spectrum depends on both the sample and the fitted edge. If you
refit the reference, update the edge first, then refresh the corrected spectrum.
For a different angular grid within the fitted range, use the
{doc}`numerical edge model in Python <../python/fermi-edge-correction>`.
