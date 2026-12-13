(how-to-gui-analyze-roi-in-imagetool)=

(imagetool-roi)=

# Data inspection and selection

Use these guides to compare linked views and extract a region of interest.

(how-to-gui-compare-linked-data)=

## Comparing data in linked ImageTools

Use linked ImageTools when several datasets share coordinates and must be inspected at
the same positions.

From Python, open the arrays together:

```python
import erlab.interactive as eri

eri.itool([data_a, data_b], link=True)
```

In Manager, select the ImageTool rows and choose {guilabel}`Link` or press
{kbd}`Ctrl+L`. Move a cursor and change a bin width to confirm that the windows follow
the same coordinates.

Linked windows share cursor positions, bin widths, cursor counts, and plot-layout
proportions. If the coordinates are not compatible, select only comparable windows or
inspect them independently. Use {guilabel}`Unlink` or {kbd}`Ctrl+Shift+L` when later
changes must remain independent.

(how-to-gui-extract-polygon-path)=

## Extracting data along a polygonal path

Use this task when a cut must follow a path that is not aligned with the data axes.

1. Right-click an image plot and choose {guilabel}`Add Polygon ROI`.
2. Drag the handles to place the vertices along the required path.
3. Click a segment to add a vertex when the path needs another point.
4. Right-click the ROI and choose {guilabel}`Edit ROI…` when you must enter exact
   coordinates.
5. Leave {guilabel}`Closed` off.
6. Right-click the ROI and choose {guilabel}`Slice Along ROI Path`.
7. Set the step size and choose a dimension name that the data does not use.
   To include the segment back to the first vertex, select {guilabel}`Close Path`.
8. Select the required {guilabel}`Result Placement` and create the result.
9. Inspect the path coordinate and the source coordinates in the new ImageTool.

The operation uses {func}`erlab.analysis.interpolate.slice_along_path`. It interpolates
the complete data volume along the path. A smaller step adds output samples, but it does
not add measured resolution. If a step would skip a vertex, reduce
{guilabel}`Step Size` or move the vertices farther apart.

(how-to-gui-mask-polygon)=

## Masking data with a polygonal ROI

Use this task when an analysis must retain values on one side of a polygon boundary.

1. Right-click an image plot and choose {guilabel}`Add Polygon ROI`.
2. Drag the handles to place the polygon vertices.
3. Click a segment to add a third vertex. Move the handles to form the boundary.
   Add more vertices as needed.
4. Right-click the ROI and choose {guilabel}`Edit ROI…` when you must enter exact
   coordinates.
5. Turn on {guilabel}`Closed`.
6. Right-click the ROI and choose {guilabel}`Mask Data with ROI`.
7. Select whether to invert the mask.
8. Select whether to trim coordinate ranges that contain only masked values.
9. Select the required {guilabel}`Result Placement` and create the result.
10. Inspect the masked region and coordinate ranges in the new ImageTool.

The operation uses {func}`erlab.analysis.mask.mask_with_polygon`. It applies the polygon
to the complete data volume, not only to the visible slice. Masked points remain missing
values unless you trim ranges that contain no retained data.

## Updating a path or mask after recalibration

On a nonuniform axis, {guilabel}`Edit ROI…` shows display positions such as
`angle_idx`. The Manager records the corresponding axis values, such as the
angle in degrees. Moving or removing the drawn ROI leaves the result unchanged.

To sample the same path or polygon on a new grid, refresh the result in the
Manager. If an original axis or its calibration is missing, restore it and
refresh again. The previous result stays visible until the update succeeds.
To change the vertices, edit the recorded step in the Manager. Enter the
values in the units of the named axes, even after reopening the workspace.
