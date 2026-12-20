# Data loading and saving

Suppose the beamline log lists a photon energy of 75 eV, but the file
header still says 70 eV. For spectra with energy measured relative to
the Fermi level, that difference changes the photoelectron momentum you
calculate from the emission angle. Check one scan before converting the
whole series.

(how-to-gui-manager-open)=

(imagetool-manager-start)=

(imagetool-manager-open)=

## Inspecting the first scan

Start `itool-manager` from your ERLabPy environment or open the
{ref}`standalone application <imagetool-manager-standalone>`. Drag a scan
into the Manager and choose the loader for your instrument. If you need
to identify the scan first, preview it in
{menuselection}`File --> Data Explorer`.

For a scan split across files, a loader that recognizes the series can
assemble it from any member. Choose the entry ending in
{guilabel}`Single File` to inspect one file in isolation.
If {guilabel}`Reduce Dimensions to Open` appears, select a value or
average over a range until the preview has two to four dimensions.

Compare the coordinates in ImageTool with the log. Look for `hv`, the
photon energy in eV. Check whether it is a single value or a scan axis.
See {ref}`data-conventions` for the other coordinates used in momentum
conversion.

(how-to-gui-correct-loaded-metadata)=

(imagetool-manager-metadata-editor)=

## Correcting an open scan

For a cut taken at a fixed photon energy, select its row in the Manager
and open {menuselection}`Edit --> Metadata Editor…`. Use {guilabel}`Fields`
to show the `hv` coordinate. Enter `75` in the row for that cut.

A mark in the upper right corner of the cell identifies an assigned value.
{guilabel}`Revert Assignment` restores the earlier value. Check the result in
ImageTool. The raw file still has its original header.

(how-to-gui-correct-manager-metadata)=

(imagetool-manager-acquisition-context)=

## Loading the rest of the series

If the photon energy stayed at 75 eV, open
{menuselection}`File --> Acquisition Context…`. Choose
{menuselection}`Add --> Add from Selected ImageTool…` and copy `hv` from
the corrected cut. Choose {guilabel}`Edit…` and set {guilabel}`If Present`
to {guilabel}`Replace Existing` to override the header. The default,
{guilabel}`Keep Existing`, only fills in missing values.

Enable {guilabel}`Apply automatically when loading data from files` and
check one more cut. Turn this off when the acquisition conditions change.
A photon energy scan needs its full `hv` axis.

If the value changes from file to file, use {guilabel}`Spreadsheet Metadata`
in the file dialog to match each scan to a row in the log.
See {ref}`io-spreadsheet-metadata` for the matching rules.

(how-to-gui-export-data-from-imagetool)=

(imagetool-export)=

## Sharing the corrected data

In ImageTool, choose {menuselection}`File --> Save As…` and give the file
a new name. This saves the array with any accepted filters, including
dimensions outside the current view. Reopen the file and check `hv`.

Use NetCDF or HDF5 to keep coordinates such as `hv`. An Igor Binary Wave
(`.ibw`) omits auxiliary coordinates and replaces nonuniform scales with
indices. See {func}`erlab.io.igor.save_wave`. To keep the analysis history
and open windows together, {ref}`save a workspace <how-to-gui-save-manager-workspace>`.
