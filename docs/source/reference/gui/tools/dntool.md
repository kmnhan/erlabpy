(guide-dntool)=

# dntool

{func}`erlab.interactive.dntool` uses the pretrained model from
{cite:t}`kim2021denoise` to reduce noise in an angle–energy image.
Right-click an image with an `eV` axis in ImageTool and choose
{guilabel}`dntool`.

After {guilabel}`Run denoise`, compare the same energy distribution
curve in the input and the result. Check weak peaks and linewidths
against the original spectra before interpreting a change in line shape.

{guilabel}`Execution provider` sets the hardware used for inference.
{guilabel}`Automatic` tries CUDA, CoreML and the CPU in that order.
CoreML can take longer on the first run. See
{func}`erlab.analysis.image.ml.denoise` for the model and grid options.

For a full scan, {menuselection}`Edit --> Denoise…` in ImageTool processes
one plane at a time. Keep {guilabel}`Restore original grid` selected to
retain the input coordinates. With Dask, each chunk must span the full
energy axis and the selected angle axis.

The output and copied code use the last completed run. After changing
a setting, run the model again and refresh the output. The saved result
can reopen without the model. Repeating the calculation with a custom
model requires the file at its recorded path.
