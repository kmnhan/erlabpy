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

- The first checkbox enables/disables undoing of software edge correction for straight analyzer slits that some analyzers apply automatically (currently only tested with Scienta DA30L).

- In the next section, you must specify the location of the first order mesh peaks in the FFT of the data.

  - Drag the two yellow targets on the FFT plot over the two first order mesh peaks by dragging them with the mouse.
  - Alternatively, an automatic search can be performed by clicking {guilabel}`Find` under {guilabel}`Auto locate peaks`.

- In the final section, several parameters for mesh removal are provided. For more information on these parameters, see the documentation for {func}`erlab.analysis.mesh.remove_mesh`. You may have to experiment with these parameters to achieve optimal results for your dataset.

- Once you are satisfied with the parameters, click {guilabel}`Go!` to perform mesh removal.

You can open the corrected scan and the extracted mesh in separate ImageTool
windows. The corrected scan keeps all input dimensions. The mesh has only the
`alpha` and `eV` dimensions.

Changing the controls leaves both results and their copied code unchanged until
you select {guilabel}`Go!` again. In the Manager, select {guilabel}`Refresh` on
either output or enable {guilabel}`Auto` to use the new result. Opening the
outputs or reopening a saved workspace does not repeat mesh removal.
A standalone tool file includes the input and both results. You can reopen
it without the original workspace.

:::{note}
Mesh removal is currently experimental and may not work well for all datasets, and may introduce unwanted artifacts. Please use with caution and verify the results carefully.
:::
