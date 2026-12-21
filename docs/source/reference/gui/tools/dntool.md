(guide-dntool)=

# dntool

{func}`erlab.interactive.dntool` uses the pretrained model from
{cite:t}`kim2021denoise` to reduce noise in an angle–energy image.
Right-click an image with an `eV` axis in ImageTool and choose
{guilabel}`dntool`.

```python
import erlab.interactive as eri

eri.dntool(data)
```

{guilabel}`Execution provider` selects the hardware used for inference.
See {func}`erlab.analysis.image.ml.denoise` for the model and grid options.
After {guilabel}`Run denoise`, compare weak peaks and linewidths with the
original spectra before interpreting a change in line shape.

For a full scan, {menuselection}`Edit --> Denoise…` in ImageTool processes
one plane at a time. Keep {guilabel}`Restore original grid` selected to
retain the input coordinates. With Dask, each chunk must span the full
energy axis and the selected angle axis.

The output and copied code use the last completed run. After changing
a setting, choose {guilabel}`Run denoise` again. In the Manager, refresh
the output or enable {guilabel}`Auto`.

Workspaces and standalone tool files store the completed result. You can
reopen it without the model. To repeat the calculation or run the copied
code with a custom model, keep the file at its recorded path.
