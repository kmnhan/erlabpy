(guide-dtool)=

# dtool

{func}`erlab.interactive.dtool` uses derivatives to make dispersing
features easier to see. Right-click an image in ImageTool and choose
{guilabel}`dtool`, or use the {ref}`%dtool magic <interactive-misc-magics>`
in IPython.

```python
import erlab.interactive as eri

eri.dtool(data)
```

```{image} ../../../images/dtool_light.png
:align: center
:alt: Original spectrum above the curvature image, with smoothing controls on the left
:class: only-light
```

:::{only} format_html

```{image} ../../../images/dtool_dark.png
:align: center
:alt: Original spectrum above the curvature image, with smoothing controls on the left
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
   {guilabel}`Auto` off for the result.
2. Change the derivative or smoothing settings.
3. Choose {guilabel}`Open in ImageTool` again and select
   {guilabel}`Open New` to compare the two results.

The first window keeps its data and copied code until you
{guilabel}`Refresh` it. Changing the color limits leaves the calculation
unchanged.
