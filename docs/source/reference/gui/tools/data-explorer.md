(guide-data-explorer)=

# Data explorer

```{image} ../../../images/explorer_light.png
:align: center
:alt: File browser with the metadata and spectrum of the selected scan
:class: only-light
```

:::{only} format_html

```{image} ../../../images/explorer_dark.png
:align: center
:alt: File browser with the metadata and spectrum of the selected scan
:class: only-dark
```

:::

Open {menuselection}`File --> Data Explorer` ({kbd}`Ctrl+E`) in the
Manager to browse folders, preview scans and metadata, and queue files
for loading. See {ref}`how-to-gui-manager-open` for scans split across files.

The general loaders support xarray HDF5 (`.h5`), NetCDF (`.nc`, `.nc4`,
`.cdf`), Zarr (`.zarr`), and Igor (`.ibw`, `.pxt`) files.

{func}`erlab.interactive.data_explorer` and
`python -m erlab.interactive.explorer` open a standalone browser.
You can preview files there. Opening them in ImageTool requires a
running Manager.
