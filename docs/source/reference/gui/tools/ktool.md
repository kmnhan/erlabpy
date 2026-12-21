(guide-ktool)=

# ktool

Interactive conversion from angles to momentum space. `ktool` supports constant-energy
`alpha`/`beta` maps, angle-energy `alpha`/`eV` cuts with a fixed `beta` coordinate,
and 3D angle volumes.

There are four ways to start `ktool`.

1. {meth}`xarray.DataArray.kspace.interactive`

   ```python
   data.kspace.interactive()
   ```

2. {func}`erlab.interactive.ktool`

   This option is recommended because the name of the input data will be automatically detected and applied to the generated code that is copied to the clipboard.

   ```python
   import erlab.interactive as eri

   eri.ktool(data)
   ```

3. From the ImageTool View menu

   Click {menuselection}`View --> Open ktool`.

   The button will be disabled if the data is not compatible with {func}`ktool <erlab.interactive.ktool>`.

   When the ImageTool data contains both `alpha` and `beta` dimensions, the normal emission values are set from the active cursor position.

   If a rotation guideline is visible on the main image, the guideline's angle and center will be applied instead.

4. From IPython using the `%ktool` magic described in {ref}`interactive-misc-magics`.

If the analyzer configuration or a required coordinate is missing,
ktool opens {guilabel}`Edit Input Coordinates`. Use the values recorded
for the measurement. See {doc}`../../../explanation/momentum-conversion`
for the angle conventions.

The GUI has three tabs: {guilabel}`Parameters`, {guilabel}`Visualization`, and
{guilabel}`Overlays`.

```{image} ../../../images/ktool_1_light.png
:align: center
:alt: Emission angles and momentum conversion parameters beside the preview
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ktool_1_dark.png
:align: center
:alt: Emission angles and momentum conversion parameters beside the preview
:class: only-dark
```

:::

The first tab is for setting the experimental geometry and momentum conversion
parameters. The image is updated in real time as you change the parameters. For
angle-energy cuts, the preview keeps the full energy axis and displays the converted
`k`/`eV` cut.

On the {guilabel}`Parameters` tab, {guilabel}`Normal Emission` gives
the measured angles at which electrons leave the sample perpendicular
to its surface. These angles set the origin of in-plane momentum.

Use the experimental alignment to check normal emission. The intensity
maximum can lie elsewhere because photoemission intensity also depends
on the transition matrix elements.

{guilabel}`Bounds` and {guilabel}`Resolution` set the range and spacing
of the output grid. Finer spacing increases the size of the array without
improving the experimental momentum resolution.

Clicking {guilabel}`Copy to clipboard` will copy the code for conversion to the
clipboard, including any selected configuration change and momentum-conversion
settings.

Enable {guilabel}`Jacobian correction` to convert intensity per recorded angle to
intensity per momentum interval or area. For a photon
energy scan, the correction applies at each photon energy. It does
not include a factor for the conversion from $h\nu$ to $k_z$.
See {ref}`explanation-kspace-jacobian`.

{guilabel}`Open in ImageTool` performs a full conversion. When `ktool` was opened from
an ImageTool in the manager, the converted data opens as a child row under `ktool`;
outside the manager, it opens as a normal standalone ImageTool window.

In the Manager, changing the geometry or grid can make an existing
result stale. {guilabel}`Refresh` converts the scan with the new settings.
Enable {guilabel}`Auto` to update it automatically. Changing an overlay
or the preview energy leaves the result current.

```{image} ../../../images/ktool_2_light.png
:align: center
:alt: Momentum map and Brillouin zone overlay in the Visualization tab
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ktool_2_dark.png
:align: center
:alt: Momentum map and Brillouin zone overlay in the Visualization tab
:class: only-dark
```

:::

The second tab provides visualization options. You can overlay Brillouin zones and
high symmetry points on momentum-momentum or momentum-`kz` previews, adjust colors,
and optionally preview n-fold symmetrized constant energy contours for maps.
Brillouin-zone and symmetry previews are disabled for angle-energy cuts.

The Brillouin zone {guilabel}`angle` rotates the reciprocal lattice about $k_z$.
A positive angle turns $+k_x$ toward $+k_y$. On photon energy scans, the horizontal
axis follows the displayed momentum ($k_x$ or $k_y$) and the vertical axis stays
along $+k_z$. The angle changes only the overlay.

:::{note}

The symmetrization preview uses the same rotational averaging as
{func}`erlab.analysis.transform.symmetrize_nfold`, but it only affects the displayed
image in `ktool`. {guilabel}`Open in ImageTool` and {guilabel}`Copy to clipboard` still use
the unsymmetrized momentum-converted data.

:::

(ktool-overlays)=

## Overlays

You can add ellipses in momentum coordinates and overlay reference images to the
converted data. The controls are available for $k_x$–$k_y$ previews. Enable
{guilabel}`Show angle plot` to see the overlays projected onto the recorded angles.
Overlays stay fixed in physical $k_x$ and $k_y$ coordinates while you adjust the
conversion parameters.

### Pockets

Select {guilabel}`Add` to add a pocket, then drag its center, radius, or rotation
handles to adjust its size. See {ref}`angle-calculator-pockets` for detailed controls
and copying between windows.

### Reference image

Open a PNG or JPEG image that shows band contours in momentum space and set its center,
{guilabel}`Image width` in Å⁻¹, and rotation in momentum space. Scaling preserves the
aspect ratio. Reduce {guilabel}`Opacity` to see the data underneath. After alignment,
enable {guilabel}`Lock image` to prevent accidental dragging.

## Python options

You can pass some parameters to customize the GUI. For example, you can set the Brillouin zone size/orientation and the colormap like this:

```python
import numpy as np

data.kspace.interactive(
    avec=np.array([[-3.485, 6.03], [6.97, 0.0]]), rotate_bz=30.0, cmap="viridis"
)
```

The rows of `avec` are the real-space lattice vectors in Å. The rotation angle
`rotate_bz` is in degrees.

For all available parameters, see the documentation for {func}`erlab.interactive.ktool`.
