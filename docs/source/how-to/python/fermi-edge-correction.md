(fermi edge fitting)=

(how-to-python-fermi-edge-correction)=

# Fermi edge correction

Use a measured reference spectrum with known temperature and energy units. The
reference and the data to correct must use the same analyzer settings and the same
detector-coordinate definition. Restrict the correction to the detector-coordinate
range covered by the reference fit.

For the corresponding Manager workflow, see
{doc}`../gui/fermi-edge-correction`.

(how-to-python-correct-fermi-edge)=

## Curved Fermi edge correction

Choose a range that covers the edge at every angle. Supply the reference
temperature (`sample_temperature`) in K and the estimated Gaussian energy
resolution (`energy_resolution`, full width at half maximum) in eV.

```python
import erlab.analysis as era

edge_fit = era.gold.poly(
    gold_reference,
    angle_range=(-15, 15),
    eV_range=(-0.2, 0.2),
    temp=sample_temperature,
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
check the fitted edge positions. The correction subtracts the edge
energy at each angle.

```python
import xarray as xr

edge_model = xr.load_dataarray("edge_model.nc")
edge_positions = era.gold.evaluate_edge(data, edge_model)
edge_positions.plot()
corrected = era.gold.correct_with_edge(data, edge_model)
```

Use `use_step_edge=True` and a unit-checked resolution estimate when the reference
temperature is missing or unreliable. Do not derive an angle-dependent correction from
sample-band positions.

See {func}`erlab.analysis.gold.poly` and
{func}`erlab.analysis.gold.correct_with_edge` for accepted inputs and fit output.

(how-to-python-fit-fermi-edge-separate-ranges)=

## Separate EDC fit ranges

Use a separate fit range for each energy distribution curve (EDC) when the edge
position changes substantially across a measured reference or when other spectral
features make one fixed range unreliable. Set one outer energy range that contains
the edge and usable background for every EDC.

```python
import erlab.analysis as era

edge_energy_range = (-0.35, 0.20)
edge_fit = era.gold.poly(
    gold_reference,
    angle_range=(-15, 15),
    eV_range=edge_energy_range,
    adaptive=True,
    temp=sample_temperature,
    resolution=energy_resolution,
    vary_temp=False,
    degree=2,
    plot=True,
)
```

Inspect a difficult EDC and its estimated range when you need to check the selection:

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
    temp=sample_temperature,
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

Supply the measured temperature and an energy-resolution estimate in electronvolts.
Use `use_step_edge=True` when the temperature is missing or unreliable. Adaptive range
selection detects a falling edge. Do not use it to derive a reference correction from
sample-band positions.

The outer `eV_range` limits the data available to every fit. With `adaptive=True`,
ERLabPy estimates a separate interval inside that limit for each EDC. The estimate uses
the expected thermal and instrumental edge width. It changes the fit region, not the
edge model.

See {func}`erlab.analysis.gold.guess_edge_fit_range` for the estimator requirements.
