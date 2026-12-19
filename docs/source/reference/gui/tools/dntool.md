(guide-dntool)=

# dntool

`dntool` denoises a two-dimensional angle-energy image with
{func}`erlab.analysis.image.ml.denoise`, which uses the pretrained model from
{cite:t}`kim2021denoise`.

```python
import erlab.interactive as eri

eri.dntool(data)
```

You can also open `dntool` from the right-click menu of an ImageTool image that includes
an `eV` dimension.

Select **Run denoise** to start processing. The model and processing options are
described in {func}`erlab.analysis.image.ml.denoise`.

**Execution provider** defaults to **Automatic**, which uses CUDA, then CoreML, then CPU
according to availability. You can also select a provider directly. If the selected
accelerator is unavailable, use **CPU** or **Automatic**. CoreML can take longer on the
first run while it prepares the model. The provider choice is saved with the tool and
included in copied code and result history.

The output in ImageTool uses the last completed result. Changing a setting leaves
that result and its copied code unchanged. Select **Run denoise** to apply the new
settings. In the Manager, select **Refresh** on the output or enable **Auto** to
use the new result.

A saved workspace and a standalone tool file both preserve the completed
result. You can open the standalone file without the workspace or the model.
To denoise a new input or run the copied code, keep the custom model file at
its recorded path.
