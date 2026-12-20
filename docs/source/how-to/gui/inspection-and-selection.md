(how-to-gui-analyze-roi-in-imagetool)=

(imagetool-roi)=

# Data inspection and selection

On a constant-energy map you can often see several bands crossing the region
of interest. To follow one band in energy, draw a path across it and extract
an energy–momentum cut. To exclude a region from the analysis, draw a closed
polygon instead.

## Preparing a constant-energy map

You need a scan with two momentum axes (`kx` and `ky`) and an energy axis
(`eV`). If your scan has two angular axes, check the
{doc}`energy calibration <fermi-edge-correction>` and the
{ref}`photon energy <how-to-gui-correct-loaded-metadata>` first.

Choose {menuselection}`View --> Open ktool` in the angular scan. Check
{guilabel}`Normal Emission` against the sample alignment. For example,
if a pocket should be centered at a known high-symmetry point, check its
position on the unsymmetrized map.

In {ref}`ktool <guide-ktool>`, choose {guilabel}`Open in ImageTool`.
Even if you symmetrized the preview or selected a narrow energy
interval, the result contains the full, unsymmetrized scan.

In the momentum scan, use the arrows in the cursor panel to bring `kx` and
`ky` into the main image. Set the energy cursor to $E-E_F=0$ to inspect
the intensity at the Fermi level.

The shaded interval on the energy axis shows which channels contribute to
the average. Widen it in the binning panel if the map is noisy. Check that
nearby contours still separate. The bin width changes the view and leaves
the energy sampling of the scan intact.

(how-to-gui-extract-polygon-path)=

## Taking a cut through a band

Right-click the map and choose {guilabel}`Add Polygon ROI`. Drag the end
points so the line crosses the band. Click a segment to add a bend, for
example to pass through a high-symmetry point. For precise positions,
right-click the line and choose {guilabel}`Edit ROI…`.

Leave the path open. Right-click it and choose {guilabel}`Slice Along ROI Path`.
Use a {guilabel}`Step Size` close to the momentum spacing of the map. If a
short segment would lose a vertex, reduce the step. Choose
{guilabel}`Open Child Window` to keep the map beside the cut.

The new image shows intensity versus energy and distance along the path.
Distance starts at the first vertex. The original $k_x$ and $k_y$ values
remain available as coordinates along the cut. The interpolation uses the
entire energy range, even if the map showed just a few energy channels.
See {func}`erlab.analysis.interpolate.slice_along_path`. If the cut crosses
an isolated band, you can now {doc}`trace its dispersion <curve-fitting>`.

(how-to-gui-mask-polygon)=

## Keeping or excluding a region

To isolate a pocket, draw at least three vertices around it. In
{guilabel}`Edit ROI…`, select {guilabel}`Closed`. Right-click the polygon
and choose {guilabel}`Mask Data with ROI`.

By default, the result keeps the intensity inside the polygon. Use
{guilabel}`Invert Mask` to exclude the interior, for example to remove a
region with a detector artifact. {guilabel}`Drop Masked Values` trims
coordinate ranges that contain no remaining data. Masked points within the
remaining rectangle stay missing.

The same boundary applies at every energy. Move the energy cursor through
the result to check whether the dispersing band leaves the polygon. See
{func}`erlab.analysis.mask.mask_with_polygon`.

(how-to-gui-compare-linked-data)=

## Comparing two scans at the same coordinates

For scans on compatible axes, select both rows in the Manager and choose
{guilabel}`Link`. Move the energy cursor in one window and check the value
in the other. Bin widths follow the cursor too. You can also open linked
windows from Python with {func}`erlab.interactive.itool`.

```python
import erlab.interactive as eri

eri.itool([scan_a, scan_b], link=True)
```

Linking synchronizes the views. If you need the two arrays on a common
grid for a calculation, see {ref}`how-to-gui-keep-source-after-transform`.

## Changing the selection after recalibration

The Manager records the vertices when you create the result. Moving the
drawing later leaves that result unchanged. To move the cut, edit the step
in the result's history. To sample the same path on a revised grid, refresh
the result.

On a nonuniform axis, {guilabel}`Edit ROI…` can show display indices such
as `angle_idx`. The history stores the corresponding physical coordinates.
Enter angles in degrees when editing a step recorded in degrees.
