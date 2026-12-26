(guide-meshtool)=

# meshtool

Interactive tool for removing grid-like mesh artifacts from fixed mode ARPES data.

The GUI can be invoked with {func}`erlab.interactive.meshtool`:

```python
import erlab.interactive as eri

eri.meshtool(data)
```

It can also be opened from the ImageTool View menu with {menuselection}`View --> Open meshtool`.

The `%meshtool` magic (see {ref}`interactive-misc-magics`) provides a quick way to launch it from IPython.

```{image} ../../../images/meshtool_light.png
:align: center
:alt: meshtool
:class: only-light
```

:::{only} format_html

```{image} ../../../images/meshtool_dark.png
:align: center
:alt: meshtool
:class: only-dark
```

:::

This tool accepts any DataArray with `eV` and `alpha` dimensions. When additional dimensions are present, the data will be averaged over those dimensions to detect the mesh pattern. `meshtool` then applies the detected mesh parameters to the full input DataArray.

If the analyzer software has already straightened the Fermi edge, it
may have distorted the mesh. {guilabel}`Undo edge correction` compensates
for this before detection. This option has only been tested on a Scienta
DA30L.

1. Choose {guilabel}`Find` under {guilabel}`Auto locate peaks`.
2. Position the two yellow markers on first-order mesh peaks along
   two different directions in the Fourier transform.
3. Choose {guilabel}`Go!` to run {func}`erlab.analysis.mesh.remove_mesh`
   on the full array.

The corrected scan keeps all dimensions. The extracted mesh has only
`alpha` and `eV`. Mesh removal is experimental. If a dispersing band
appears in the extracted mesh or new fringes appear in the corrected
image, recheck the peak positions and mask widths.

Both outputs and their copied code keep the last completed calculation
until you select {guilabel}`Go!` again. In the Manager, use
{guilabel}`Refresh` or enable {guilabel}`Auto` to update an open output.
A workspace or standalone tool file saves both results.
