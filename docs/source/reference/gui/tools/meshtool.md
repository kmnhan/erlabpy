(guide-meshtool)=

# meshtool

In fixed mode, the detector mesh can leave a periodic pattern on an
angle–energy image. {func}`erlab.interactive.meshtool` uses peaks in
the Fourier transform to estimate this pattern. Open it with
{menuselection}`View --> Open meshtool` in ImageTool.

In Python, use the function below or the
{ref}`%meshtool magic <interactive-misc-magics>` in IPython.

```python
import erlab.interactive as eri

eri.meshtool(data)
```

```{image} ../../../images/meshtool_light.png
:align: center
:alt: Mesh removal controls and the Fourier transform of an angle–energy image
:class: only-light
```

:::{only} format_html

```{image} ../../../images/meshtool_dark.png
:align: center
:alt: Mesh removal controls and the Fourier transform of an angle–energy image
:class: only-dark
```

:::

The input needs `alpha` and `eV` dimensions. For a scan with additional
dimensions, the tool averages over them to locate the mesh peaks. The
correction assumes that the same pattern applies to the whole scan.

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
