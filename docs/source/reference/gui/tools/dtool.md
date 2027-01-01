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

dtool applies interpolation and smoothing before differentiation.
For a derivative or one-dimensional curvature, choose the dimension
along which to differentiate. A derivative can amplify noise. When
increasing the smoothing, check that nearby peaks remain distinct.

{guilabel}`Copy code to clipboard` reproduces the preview, including each
smoothing pass. {guilabel}`Open in ImageTool` restores the original axis
order. The Manager includes this step in {guilabel}`Copy Full Code`.
You can also right-click either plot to open its data in ImageTool.

## Comparing two derivative settings

1. In a managed dtool, choose {guilabel}`Open in ImageTool`. Leave
   automatic updates off for the result.
2. Change the derivative or smoothing settings.
3. Choose {guilabel}`Open in ImageTool` again and select
   {guilabel}`Open New` to compare the two results.

The first window keeps its data and copied code until you choose
{guilabel}`Update`. Changing the color limits leaves the calculation
unchanged.
