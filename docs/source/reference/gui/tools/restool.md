(guide-restool)=

# restool

Use {func}`erlab.interactive.restool` to estimate the energy resolution
from the Fermi edge of a metallic reference. Right-click a two-dimensional
image with an `eV` axis in ImageTool and choose {guilabel}`restool`.

The tool averages the spectra over the selected angle or momentum range
to form one energy distribution curve (EDC). Check that the edge position
is constant across the range. Averaging over a curved edge broadens the
EDC. For an angle-dependent correction, see {ref}`guide-goldtool`.

{class}`FermiEdgeModel <erlab.analysis.fit.models.FermiEdgeModel>`
includes both thermal broadening and a Gaussian instrumental response.
If you know the reference temperature, enter it in kelvin and select
{guilabel}`Fix` beside it. Fit the Gaussian width, given as the full
width at half maximum in eV. Check the stability of the estimate as you
vary the fit interval.

{guilabel}`Refit after update` repeats the fit when the Manager updates
the input image.
