(guide-restool)=

# restool

{func}`erlab.interactive.restool` estimates the energy resolution from the
Fermi edge of a metallic reference. Right-click a two-dimensional image
with an `eV` axis in ImageTool and choose {guilabel}`restool`. From IPython,
use the {ref}`%restool magic <interactive-misc-magics>`.

```python
import erlab.interactive as eri

eri.restool(data)
```

restool averages the spectra over the selected angle or momentum range to
form one energy distribution curve (EDC). Use a range where the edge
position is constant. Averaging over a curved edge broadens the EDC.
For an angle-dependent correction, see {ref}`guide-goldtool`.

{class}`FermiEdgeModel <erlab.analysis.fit.models.FermiEdgeModel>` includes
thermal broadening and a Gaussian instrumental response. If you know the
reference temperature, enter it in kelvin and select {guilabel}`Fix` beside
it. The Gaussian full width at half maximum gives the energy resolution
in eV.

{guilabel}`Refit after update` repeats the fit when the Manager updates
the input image.
