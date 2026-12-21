(guide-ktool)=

# ktool

{func}`erlab.interactive.ktool` converts emission angles to crystal
momentum. Open it with {menuselection}`View --> Open ktool` in ImageTool,
{meth}`xarray.DataArray.kspace.interactive` in Python, or the
{ref}`%ktool magic <interactive-misc-magics>` in IPython.

```python
import erlab.interactive as eri

eri.ktool(data)
```

The tool accepts constant-energy maps (`alpha`, `beta`), energy–angle
cuts (`alpha`, `eV` with a fixed `beta`), and three-dimensional scans
such as a series of cuts at different photon energies.

If the analyzer configuration or a required coordinate is missing,
ktool opens {guilabel}`Edit Input Coordinates`. Use the values recorded
for the measurement. See {doc}`../../../explanation/momentum-conversion`
for the angle conventions.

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

On the {guilabel}`Parameters` tab, {guilabel}`Normal Emission` gives
the measured angles at which electrons leave the sample perpendicular
to its surface. These angles set the origin of in-plane momentum.
On an angular map, ImageTool uses the active cursor as a starting point.
A visible rotation guideline supplies its center and orientation instead.

Use the experimental alignment to check normal emission. The intensity
maximum can lie elsewhere because photoemission intensity also depends
on the transition matrix elements.

{guilabel}`Bounds` and {guilabel}`Resolution` set the range and spacing
of the output grid. Finer spacing increases the size of the array without
improving the experimental momentum resolution.

Equal angular intervals generally span different momentum intervals.
Enable {guilabel}`Jacobian correction` to express intensity per unit
momentum on a cut or per unit area on a momentum map. For a photon
energy scan, the correction applies at each photon energy. It does
not include a factor for the conversion from $h\nu$ to $k_z$.
See {ref}`explanation-kspace-jacobian`.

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

On an energy–angle cut, the preview keeps the full energy axis.
For a map, the selected energy interval and the
{func}`rotational averaging <erlab.analysis.transform.symmetrize_nfold>`
on the {guilabel}`Visualization` tab affect only the preview.
{guilabel}`Open in ImageTool` and {guilabel}`Copy to clipboard` use the
full, unsymmetrized input.

In the Manager, changing the geometry or grid can make an existing
result stale. {guilabel}`Refresh` converts the scan with the new settings.
Enable {guilabel}`Auto` to update it automatically. Changing an overlay
or the preview energy leaves the result current.

(ktool-overlays)=

## Overlays

The {guilabel}`Visualization` tab can show Brillouin zone boundaries
and high-symmetry points on $k_x$–$k_y$ and $k_\parallel$–$k_z$ maps.
Use the lattice vectors and orientation for your sample.

The Brillouin zone {guilabel}`angle` rotates the reciprocal lattice about
$k_z$. A positive angle turns $+k_x$ toward $+k_y$. On a photon energy
scan, the horizontal axis follows the displayed momentum ($k_x$ or $k_y$)
and the vertical axis points along $+k_z$. The angle changes only the
overlay.

On a $k_x$–$k_y$ map, the {guilabel}`Overlays` tab also accepts elliptical
pockets and reference images. These stay fixed in momentum space as you
adjust the angles. {guilabel}`Show angle plot` projects the contours onto
the measured angular coordinates.

### Pockets

Choose {guilabel}`Add` and drag the handles to set the center, radii, and
orientation. You can {ref}`copy pockets between windows
<angle-calculator-pockets>`.

### Reference image

Open a PNG or JPEG image that shows band contours in momentum space and set its center,
{guilabel}`Image width` in Å⁻¹, and rotation in momentum space. Scaling preserves the
aspect ratio. Reduce {guilabel}`Opacity` to see the data underneath. After alignment,
enable {guilabel}`Lock image` to prevent accidental dragging.

## Python options

Pass the real-space lattice vectors in Å as `avec` and the overlay rotation
in degrees as `rotate_bz`. The accessor accepts the same display options
as {func}`erlab.interactive.ktool`.

```python
import numpy as np

data.kspace.interactive(
    avec=np.array([[-3.485, 6.03], [6.97, 0.0]]), rotate_bz=30.0, cmap="viridis"
)
```
