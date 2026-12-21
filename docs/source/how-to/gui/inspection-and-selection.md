(how-to-gui-analyze-roi-in-imagetool)=

(imagetool-roi)=

# Data inspection and selection

Link windows to compare data at the same coordinates. Use a region of
interest (ROI) to take a cut along a path or to mask part of an image.

(how-to-gui-compare-linked-data)=

## Comparing data in linked ImageTools

Select ImageTools with compatible axes in the Manager and choose
{guilabel}`Link` or press {kbd}`Ctrl+L`. Linked windows share cursor
positions, bin widths, cursor counts, and plot proportions. Choose
{guilabel}`Unlink` or press {kbd}`Ctrl+Shift+L` to adjust them independently.

In Python, pass the arrays together to {func}`erlab.interactive.itool`.

```python
import erlab.interactive as eri

eri.itool([data_a, data_b], link=True)
```

(how-to-gui-extract-polygon-path)=

## Extracting data along a polygonal path

1. Right-click an image and choose {guilabel}`Add Polygon ROI`.
2. Drag the handles to position the path. Click a segment to add a vertex.
   To enter exact coordinates, right-click the path and choose
   {guilabel}`Edit ROI…`.
3. Right-click the path and choose {guilabel}`Slice Along ROI Path`.
   Set {guilabel}`Step Size` and choose an unused dimension name. Select
   {guilabel}`Close Path` to include the segment back to the first vertex.

The new coordinate measures distance from the first vertex. The original
coordinates remain available along the path.
{func}`erlab.analysis.interpolate.slice_along_path` interpolates the full
array. A smaller step adds samples without improving the measured resolution.

(how-to-gui-mask-polygon)=

## Masking data with a polygonal ROI

1. Right-click an image and choose {guilabel}`Add Polygon ROI`.
2. Click a segment to add a third vertex. Drag the handles to trace the
   boundary.
3. Right-click the polygon and choose {guilabel}`Mask Data with ROI`.
   Select {guilabel}`Invert Mask` to exclude the interior.

## Updating a path or mask after recalibration

On a nonuniform axis, {guilabel}`Edit ROI…` shows display positions such as
`angle_idx`. The Manager records the corresponding axis values, such as the
angle in degrees. Moving or removing the drawn ROI leaves the result unchanged.

To sample the same path or polygon on a new grid, refresh the result in the
Manager. If an original axis or its calibration is missing, restore it and
refresh again. The previous result stays visible until the update succeeds.
To change the vertices, edit the recorded step in the Manager. Enter the
values in the units of the named axes, even after reopening the workspace.
