(guide-dtool)=

# dtool

{func}`erlab.interactive.dtool` highlights dispersing features in an
image. Right-click an energy–momentum cut in ImageTool and choose
{guilabel}`dtool`. Compare the result with the original intensity before
you identify a band.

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

Interpolation and smoothing precede differentiation. To emphasize a
peak in an energy distribution curve, take a derivative along the
energy axis. To emphasize a peak in a momentum distribution curve,
choose momentum. Scaled Laplace, two-dimensional curvature and minimum
gradient use both axes.

A derivative can amplify noise. Increase the smoothing gradually and
check whether nearby peaks remain distinct. The tool replaces missing
values with zero before processing. A strong line at the edge of a mask
can therefore come from the discontinuity.

{guilabel}`Copy code to clipboard` includes each smoothing pass.
{guilabel}`Open in ImageTool` also restores the original axis order.
The Manager includes that step in {guilabel}`Copy Full Code`. To compare
two settings, turn off {guilabel}`Auto` on the first result and open the
second in a new window.
