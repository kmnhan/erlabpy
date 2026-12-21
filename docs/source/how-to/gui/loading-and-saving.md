# Data loading and saving

See {ref}`ARPES data conventions <data-conventions>` for the coordinates
and attributes that the analysis tools use.

(how-to-gui-manager-open)=

## Loading data files into Manager

(imagetool-manager-start)=

### Starting the Manager

Run `itool-manager` in an environment that contains ERLabPy, or open the standalone
application. See {ref}`imagetool-manager-standalone` for standalone installation.

:::{note}
Changing bin widths for the first time after installation can take several minutes
while the application builds caches. Later launches are faster.
:::

(imagetool-manager-open)=

### Loading the files

1. Choose {menuselection}`File --> Add Data Files…` or drag files into the
   Manager. To preview files first, use {menuselection}`File --> Data Explorer`
   ({kbd}`Ctrl+E`).
2. Select the loader for your instrument. For a scan split across files,
   a loader that recognizes the series can assemble it from any member.
   Choose the entry ending in {guilabel}`Single File` to load just one file.
3. If {guilabel}`Reduce Dimensions to Open` appears, select or aggregate
   dimensions until the preview has two to four dimensions.

Use {guilabel}`Loader Extensions` for temporary load options. To supply
coordinates or attributes, use {ref}`Acquisition Context
<imagetool-manager-acquisition-context>` for shared values or
{ref}`Spreadsheet Metadata <io-spreadsheet-metadata>` to match individual
files to rows in an Excel workbook or public Google Sheet.

For arrays already in Python, see {ref}`how-to-gui-open-data-in-imagetool`.

(how-to-gui-export-data-from-imagetool)=

(imagetool-export)=

## Saving ImageTool data to a file

In ImageTool, choose {menuselection}`File --> Save As…`. This saves the
full array with any applied filters, including dimensions outside the
current view.

Use NetCDF or HDF5 to keep auxiliary coordinates and nonuniform axes.
An {func}`Igor Binary Wave <erlab.io.igor.save_wave>` (`.ibw`) omits auxiliary
coordinates and replaces nonuniform scales with indices. To keep the
windows and analysis history together, {ref}`save a workspace
<how-to-gui-save-manager-workspace>`.

(how-to-gui-correct-manager-metadata)=

(imagetool-manager-acquisition-context)=

## Applying acquisition metadata while loading

1. Choose {menuselection}`File --> Acquisition Context…`. Enter the shared
   values or use {menuselection}`Add --> Add from Selected ImageTool…` to
   copy fields from an open scan.
2. For each field, {guilabel}`Keep Existing` fills only missing values.
   To override file metadata, choose {guilabel}`Edit…` and set
   {guilabel}`If Present` to {guilabel}`Replace Existing`.
3. Enable {guilabel}`Apply automatically when loading data from files`
   and save the context.

Update or disable the context when the acquisition conditions change.

(how-to-gui-correct-loaded-metadata)=

(imagetool-manager-metadata-editor)=

## Correcting metadata after loading

1. Select the ImageTool rows in the Manager and choose
   {menuselection}`Edit --> Metadata Editor…`.
2. Use {guilabel}`Fields` to choose the coordinates and attributes to edit.
   Each row represents one ImageTool.
3. Edit or paste the values and select {guilabel}`Apply`.

A mark in the upper right corner of a cell identifies a value assigned
manually or through Acquisition Context. To restore earlier values, select
the cells and choose {guilabel}`Revert Assignment` in the toolbar.
