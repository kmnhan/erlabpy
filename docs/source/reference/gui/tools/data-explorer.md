(guide-data-explorer)=

# Data Explorer

To find a scan by its metadata, open
{menuselection}`File --> Data Explorer` in the Manager. Choose the
loader for your instrument and compare the preview with the scan log.
See {ref}`how-to-gui-manager-open` for loading a scan split across files.

```{image} ../../../images/explorer_light.png
:align: center
:alt: Data explorer window in light mode
:class: only-light
```

:::{only} format_html

```{image} ../../../images/explorer_dark.png
:align: center
:alt: Data explorer window in dark mode
:class: only-dark
```

:::

The general loaders support xarray HDF5 (`.h5`), NetCDF (`.nc`, `.nc4`,
`.cdf`), Zarr (`.zarr`) and Igor (`.ibw`, `.pxt`) files.

{func}`erlab.interactive.data_explorer` and
`python -m erlab.interactive.explorer` open a standalone browser.
You can preview files there. Opening them in ImageTool requires a
running Manager.
