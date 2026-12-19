(guide-dtool)=

# dtool

Interactive tool for visualizing dispersive data using derivative-based methods.

`dtool` can be started with {func}`erlab.interactive.dtool`:

```python
import erlab.interactive as eri

eri.dtool(data)
```

It can also be opened from the right-click context menu of any image plot in ImageTool.

The `%dtool` line magic (see {ref}`interactive-misc-magics`) provides the same entry point from notebooks.

```{image} ../../../images/dtool_light.png
:align: center
:alt: DerivativeTool window in light mode
:class: only-light
```

:::{only} format_html

```{image} ../../../images/dtool_dark.png
:align: center
:alt: DerivativeTool window in dark mode
:class: only-dark
```

:::

- If the input contains missing values, `dtool` replaces them with zero before
  interpolation or smoothing. The original data stays unchanged. Check the
  derivative near these points because a jump to zero can give a large signal.

- The first section interpolates the data to a grid prior to smoothing.

- The second section applies smoothing prior to differentiation.

- In the third section, selecting different tabs will apply different methods.
  Each tab contains parameters relevant to the selected method.

- {guilabel}`Copy code to clipboard` reproduces the preview, including each
  smoothing pass. {guilabel}`Open in ImageTool` restores the axis order of the
  original plot. The Manager includes this final transpose in
  {guilabel}`Copy Full Code` for the result.

## Comparing two derivative settings

Open the result in ImageTool from a managed `dtool` window. Leave
{guilabel}`Auto` off for the result and change the smoothing in `dtool`.
The first window keeps its previous result and copied code. Select
{guilabel}`Open in ImageTool` again and choose a new window to compare the
two results. To apply the new settings to the first result, select its row
in the Manager and use {guilabel}`Refresh`. Changing only the color limits
does not change the calculation.

You can also right-click either plot to open its data in ImageTool.
