(guide-ftool)=

# ftool

Right-click a line plot in ImageTool and choose {guilabel}`ftool` to fit
one curve. Choose the same command on an image to fit a series of curves.

In Python, {func}`erlab.interactive.ftool` uses
{class}`MultiPeakModel <erlab.analysis.fit.models.MultiPeakModel>` by
default. You can supply any one-dimensional lmfit model and an array
of {ref}`standard uncertainties <how-to-gui-weighted-fit>`.

```python
import erlab.interactive as eri

eri.ftool(data)
eri.ftool(data, model=my_model, uncertainty=standard_uncertainty)
```

In IPython, use the {ref}`%ftool magic <interactive-misc-magics>`.

```ipython
%ftool data
%ftool --model my_model data
```

In the Manager, ftool remembers the slice or line that opened it.
Enable {guilabel}`Refit after update` to repeat the fit when the source
updates with compatible data.

## Overview

Choose a model and preprocessing options on the {guilabel}`Setup` tab.
Set the parameters and run the fit on the {guilabel}`Fit` tab.

:::::{tab-set}

::::{tab-item} Setup

```{image} ../../../images/ftool_1d_setup_light.png
:align: center
:alt: Model and fit interval for one curve
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ftool_1d_setup_dark.png
:align: center
:alt: Model and fit interval for one curve
:class: only-dark
```

:::
::::

::::{tab-item} Fit

```{image} ../../../images/ftool_1d_fit_light.png
:align: center
:alt: Model parameters and fitted curve in ftool
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ftool_1d_fit_dark.png
:align: center
:alt: Model parameters and fitted curve in ftool
:class: only-dark
```

:::
::::

:::::

The dashed lines bound the fit range. {guilabel}`Plot components` shows the
contributions to the fit. Select a legend entry to hide a component and
inspect the others.

## Models and options

| Model in {guilabel}`Setup` | Options |
| --- | --- |
| {class}`MultiPeakModel <erlab.analysis.fit.models.MultiPeakModel>` | Choose the number of peaks and a Voigt, Lorentzian, or Gaussian line shape. The background can be constant, linear, polynomial, Shirley, or absent. |
| {class}`FermiEdgeModel <erlab.analysis.fit.models.FermiEdgeModel>` and {class}`StepEdgeModel <erlab.analysis.fit.models.StepEdgeModel>` | A Fermi edge or a broadened step. |
| {class}`PolynomialModel <erlab.analysis.fit.models.PolynomialModel>` | A polynomial of the selected degree. |
| {class}`TLLModel <erlab.analysis.fit.models.TLLModel>` and {class}`SymmetrizedGapModel <erlab.analysis.fit.models.SymmetrizedGapModel>` | A Tomonaga–Luttinger liquid spectrum or a symmetrized energy distribution curve (EDC). |
| {class}`lmfit.models.ExpressionModel` | A formula such as `a * x + b`. The name in `f(…)` sets the independent variable. {guilabel}`Apply` rebuilds the model. |
| {guilabel}`From file` | A model saved with {func}`lmfit.model.save_model`. |

For the multipeak model, {guilabel}`Fermi-Dirac` applies the occupation
factor. {guilabel}`Convolve` includes instrumental broadening.
{guilabel}`Oversample` sets the sampling density for the convolution.

{guilabel}`Fit ×20` repeats the fit on **one curve**. Each fit starts with
the parameters from the preceding fit.

In an expression model, use {guilabel}`Edit init script…` to define constants
and helper functions. For the fitting procedure, see {ref}`how-to-gui-fit-data`.

## Two-dimensional input

For two-dimensional input, ftool shows an image, the selected curve,
and a plot of a fitted parameter against the scan coordinate.
{guilabel}`Transpose` exchanges the fit and scan axes.
{guilabel}`Index` and the yellow cursor select the same curve.

When working in ImageTool Manager, open the parameter values in `ftool` to fit them
using their standard errors. The weighted fit omits points without a finite, positive
standard error. If no valid points remain, `ftool` does not open.

In ImageTool Manager, each parameter output keeps the parameter you selected
when you opened it. Changing the plotted parameter leaves the open outputs
unchanged. When you fit the curves again, use {guilabel}`Refresh` on an output
to read the new values or standard errors. With {guilabel}`Auto` enabled, the
output updates automatically. Both actions use the fit results already in
`ftool`. A curve without a result has a missing value.

For a complete fit with a supported model and common settings,
{guilabel}`Copy Full Code` on an output uses
{func}`erlab.analysis.fit.fit_parameter` to repeat the fit in Python and
{func}`erlab.analysis.fit.select_parameter` to select the recorded parameter.
For a subsequent weighted fit, `output="value_valid_stderr"` keeps only finite
values with finite, positive standard errors. For a partial fit, the Manager
can ask for the name of the saved parameter table instead.

:::::{tab-set}

::::{tab-item} Setup

```{image} ../../../images/ftool_2d_setup_light.png
:align: center
:alt: Image, selected curve, and model controls for a series of fits
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ftool_2d_setup_dark.png
:align: center
:alt: Image, selected curve, and model controls for a series of fits
:class: only-dark
```

:::
::::

::::{tab-item} Fit

```{image} ../../../images/ftool_2d_fit_light.png
:align: center
:alt: Fit sequence controls and fitted parameters plotted against the scan coordinate
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ftool_2d_fit_dark.png
:align: center
:alt: Fit sequence controls and fitted parameters plotted against the scan coordinate
:class: only-dark
```

:::
::::

:::::

{guilabel}`Fill mode` determines the starting values for each curve
in a {ref}`fit sequence <how-to-gui-fit-stack-with-ftool>`.

| Mode | Initial parameter values |
| --- | --- |
| {guilabel}`Previous` | Values from the preceding curve |
| {guilabel}`Extrapolate` | Linear extrapolation from the preceding two curves, or {guilabel}`Previous` when only one is available |
| {guilabel}`None` | Values already set for each curve |
