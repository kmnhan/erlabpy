(fermi edge fitting)=

(how-to-python-fermi-edge-correction)=

# Fermi edge correction

A curved Fermi edge in a gold reference indicates that the energy zero
varies along the analyzer slit. Measure the edge position at each emission
angle and subtract the fitted offset from the sample spectra. Use the
same analyzer settings and angular calibration for both scans. Only
apply the correction over the angular range covered by the fit.

For the corresponding Manager workflow, see
{doc}`../gui/fermi-edge-correction`.

(how-to-python-correct-fermi-edge)=

## Curved Fermi edge correction

Inspect the gold reference and choose a range that covers the edge
at every angle. In this example the reference was at 100 K and the
initial Gaussian full width at half maximum is 20 meV. Substitute your
measured temperature and resolution estimate.

```python
import erlab.analysis as era

reference_temperature = 100.0  # K
energy_resolution = 0.020  # eV
edge_fit = era.gold.poly(
    gold_reference,
    angle_range=(-15, 15),
    eV_range=(-0.2, 0.2),
    temp=reference_temperature,
    resolution=energy_resolution,
    vary_temp=False,
    bkg_slope=False,
    degree=2,
    plot=True,
)
```

Check whether the polynomial follows the fitted edge positions within
their uncertainties. Apply it to the reference first. The corrected
edge should lie at $E-E_F=0$ across the slit. Then use the same fit
on the sample array, `data`.

```python
corrected_gold = era.gold.correct_with_edge(gold_reference, edge_fit)
corrected = era.gold.correct_with_edge(data, edge_fit)
```

```{eval-rst}
.. plot:: how_to/fermi_edge_correction.py correct_curved_fermi_edge
   :include-source: false
   :alt: Fermi edge fit diagnostic and corrected reference map
```

By default, {func}`erlab.analysis.gold.correct_with_edge` can change the `eV`
coordinate and its length to retain the shifted spectra. The other dimensions remain
in their original order. Set `shift_coords=False` only when the output must keep the
original energy grid and shape. This setting can discard intensity at the grid
boundaries.

To reuse the fit on another detector grid, save the numerical model from
{func}`erlab.analysis.gold.edge_model_data`. It retains the polynomial coefficients
or the spline coefficients and knots.

```python
edge_model = era.gold.edge_model_data(edge_fit)
edge_model.to_netcdf("edge_model.nc")
```

On the sample grid, use {func}`erlab.analysis.gold.evaluate_edge` to
check the magnitude and sign of the shift. A fitted edge at $+8$ meV
requires a shift of $-8$ meV. The correction subtracts this fitted edge
position for you.

```python
import xarray as xr

edge_model = xr.load_dataarray("edge_model.nc")
edge_positions = era.gold.evaluate_edge(data, edge_model)
edge_positions.plot()
corrected = era.gold.correct_with_edge(data, edge_model)
```

See {func}`erlab.analysis.gold.poly` and
{func}`erlab.analysis.gold.correct_with_edge` for accepted inputs and fit output.

(how-to-python-fit-fermi-edge-separate-ranges)=

## Separate fit ranges for energy distribution curves

When the edge position varies strongly with angle, one fixed interval
can include an unwanted feature in some energy distribution curves
(EDCs). Set an outer interval that contains the edge and background at
every angle. With `adaptive=True`, each fit uses a narrower interval
inside these bounds when the estimator finds a falling edge.

```python
import erlab.analysis as era

edge_energy_range = (-0.35, 0.20)
edge_fit = era.gold.poly(
    gold_reference,
    angle_range=(-15, 15),
    eV_range=edge_energy_range,
    adaptive=True,
    temp=reference_temperature,
    resolution=energy_resolution,
    vary_temp=False,
    degree=2,
    plot=True,
)
```

To check a difficult EDC, plot the points inside the estimated interval.

```python
selected_angle = 0.0
selected_edc = gold_reference.sel(alpha=selected_angle, method="nearest")
selected_edc = selected_edc.where(
    (selected_edc.eV >= min(edge_energy_range))
    & (selected_edc.eV <= max(edge_energy_range)),
    drop=True,
)
estimated_range = era.gold.guess_edge_fit_range(
    selected_edc,
    temp=reference_temperature,
    resolution=energy_resolution,
)
estimated_edc = selected_edc.where(
    (selected_edc.eV >= estimated_range[0]) & (selected_edc.eV <= estimated_range[1]),
    drop=True,
)
estimated_edc.plot()
```

```{eval-rst}
.. plot:: how_to/fermi_edge_correction.py fit_fermi_edge_with_separate_ranges
   :include-source: false
   :alt: Three Fermi edge EDCs with independently estimated fit ranges
```

The interval depends on the expected thermal and instrumental broadening.
If the reference temperature is unknown, use `use_step_edge=True` for
a broadened step. Use a reference spectrum for this correction.
Fitting a dispersing sample band as a reference could remove its
dispersion.

See {func}`erlab.analysis.gold.guess_edge_fit_range` for the estimator requirements.
