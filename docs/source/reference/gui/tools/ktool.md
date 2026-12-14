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

The GUI has three tabs: {guilabel}`Parameters`, {guilabel}`Visualization`, and
{guilabel}`Overlays`.

```{image} ../../../images/ktool_1_light.png
:align: center
:alt: KspaceTool 1
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ktool_1_dark.png
:align: center
:alt: KspaceTool 1
:class: only-dark
```

:::

The first tab is for setting the experimental geometry and momentum conversion
parameters. The image is updated in real time as you change the parameters. For
angle-energy cuts, the preview keeps the full energy axis and displays the converted
`k`/`eV` cut.

Clicking {guilabel}`Copy to clipboard` will copy the code for conversion to the
clipboard, including any selected configuration change and momentum-conversion
settings.

Enable {guilabel}`Jacobian correction` to convert intensity per recorded angle to
intensity per momentum interval or area. See {ref}`explanation-kspace-jacobian`.

{guilabel}`Open in ImageTool` converts the full input with the same settings as the
copied code. Outside the manager, the result opens in a standalone ImageTool window.

In the Manager, the result appears as a child row under `ktool`. With {guilabel}`Auto`
off, changing the normal emission angles or grid resolution marks the result as
stale. The child keeps its previous data and copied code. Select its row and use
{guilabel}`Refresh` to apply the new settings, or enable {guilabel}`Auto` for automatic
updates. Changes to the preview energy, slice width, symmetry, or overlays leave the
full conversion unchanged.

```{image} ../../../images/ktool_2_light.png
:align: center
:alt: KspaceTool 2
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ktool_2_dark.png
:align: center
:alt: KspaceTool 2
:class: only-dark
```

:::

The second tab provides visualization options. You can overlay Brillouin zones and
high symmetry points on momentum-momentum or momentum-`kz` previews, adjust colors,
and optionally preview n-fold symmetrized constant energy contours for maps.
Brillouin-zone and symmetry previews are disabled for angle-energy cuts.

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
data.kspace.interactive(
    avec=np.array([[-3.485, 6.03], [6.97, 0.0]]), rotate_bz=30.0, cmap="viridis"
)
```

For all available parameters, see the documentation for {func}`erlab.interactive.ktool`.
