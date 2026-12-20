(guide-meshtool)=

# meshtool

In fixed mode, the detector mesh can leave a periodic pattern on an
angle–energy image. {func}`erlab.interactive.meshtool` uses peaks in
the Fourier transform to estimate this pattern. Open it with
{menuselection}`View --> Open meshtool` in ImageTool.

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

Use {guilabel}`Find` under {guilabel}`Auto locate peaks` and check the two
yellow markers. They should sit on first-order mesh peaks along two
different directions. Drag them into place if necessary.
{guilabel}`Go!` runs {func}`erlab.analysis.mesh.remove_mesh`.

Inspect both outputs. The corrected scan keeps all dimensions. The
extracted mesh has only `alpha` and `eV`. If a dispersing band appears
in the extracted mesh or new fringes appear in the corrected image,
recheck the peak positions and mask widths. Mesh removal is experimental.

The outputs and copied code keep the last completed calculation until
you run it again. A saved workspace or standalone tool file includes
both arrays.
