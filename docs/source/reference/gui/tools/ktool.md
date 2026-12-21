(guide-ktool)=

# ktool

{func}`erlab.interactive.ktool` converts emission angles to crystal
momentum. Open it from {menuselection}`View --> Open ktool` in ImageTool
or use {meth}`xarray.DataArray.kspace.interactive` in Python.

The tool accepts constant-energy maps (`alpha`, `beta`), energy–angle
cuts (`alpha`, `eV` with a fixed `beta`) and three-dimensional scans
such as a series of cuts at different photon energies. Check the
{doc}`experimental geometry <../../../explanation/momentum-conversion>`
and the energy zero before conversion.

## Geometry and momentum grid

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

{guilabel}`Normal Emission` specifies the measured angles for emission
along the sample surface normal. On an angular map, ImageTool uses the
cursor position as a starting point. A visible rotation guideline
supplies its center and orientation instead.

Check this position against the experimental alignment and known
features in several unsymmetrized constant-energy maps. Photoemission
matrix elements can shift the intensity maximum away from normal
emission. A single cut may give too little information to determine both
angles.

{guilabel}`Bounds` and {guilabel}`Resolution` set the range and spacing
of the output grid. A finer grid increases the size of the array without
improving the experimental momentum resolution.
{guilabel}`Jacobian correction` rescales intensity from an angular
interval or area to a momentum interval or area. For photon energy
scans, see {ref}`explanation-kspace-jacobian` for the treatment of $k_z$.

## Preview and full conversion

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

On an energy–angle cut the preview keeps the full energy axis. On a map
you can change the energy interval and preview rotational symmetrization
with {func}`erlab.analysis.transform.symmetrize_nfold`. This averaging
only changes the preview. {guilabel}`Open in ImageTool` and
{guilabel}`Copy to clipboard` use the full, unsymmetrized input.

In the Manager, changing the geometry or grid can make an existing
result stale. {guilabel}`Refresh` converts the scan with those new
settings. Changing an overlay or preview energy leaves the result current.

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

On a $k_x$–$k_y$ map, the {guilabel}`Overlays` tab also accepts
{ref}`elliptical pockets <angle-calculator-pockets>` and a PNG or JPEG
reference image. Set {guilabel}`Image width` in Å⁻¹. The image keeps
its aspect ratio. The overlays stay fixed in momentum space as you
adjust the angles. {guilabel}`Show angle plot` projects the same
contours onto the measured angular coordinates.
