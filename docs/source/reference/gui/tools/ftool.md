(guide-ftool)=

# ftool

Use {guilabel}`ftool` on a line plot to fit one curve or on an image to fit a
series of curves. For a worked example, see
{ref}`how-to-gui-fit-stack-with-ftool`.

The ImageTool context menu opens the current line or slice. In Python,
{func}`erlab.interactive.ftool` also accepts an lmfit model and measurement
uncertainties. See {ref}`interactive-misc-magics` for the IPython shortcut.

```python
import erlab.interactive as eri

eri.ftool(intensity, model=model, uncertainty=std_dev)
```

`std_dev` gives one standard deviation in intensity units. It sets the error
bars and its reciprocal sets the fit weights. It can omit dimensions if the
shared coordinates match and the array broadcasts to the data shape. Values
must be finite and positive wherever the intensity is finite.

## Model and fit range

:::::{tab-set}

::::{tab-item} Setup

```{image} ../../../images/ftool_1d_setup_light.png
:align: center
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ftool_1d_setup_dark.png
:align: center
:class: only-dark
```

:::
::::

::::{tab-item} Fit

```{image} ../../../images/ftool_1d_fit_light.png
:align: center
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ftool_1d_fit_dark.png
:align: center
:class: only-dark
```

:::
::::

:::::

The dashed lines bound the fit range. {guilabel}`Plot components` shows the
contributions to the fit. Select a legend entry to hide a component and
inspect the others.

| Model in {guilabel}`Setup` | Options |
| --- | --- |
| {class}`MultiPeakModel <erlab.analysis.fit.models.MultiPeakModel>` | Voigt, Lorentzian or Gaussian peaks. The background can be constant, linear, polynomial, Shirley or absent. |
| {class}`FermiEdgeModel <erlab.analysis.fit.models.FermiEdgeModel>` and {class}`StepEdgeModel <erlab.analysis.fit.models.StepEdgeModel>` | A Fermi edge or a broadened step. |
| {class}`PolynomialModel <erlab.analysis.fit.models.PolynomialModel>` | A polynomial of the selected degree. |
| {class}`TLLModel <erlab.analysis.fit.models.TLLModel>` and {class}`SymmetrizedGapModel <erlab.analysis.fit.models.SymmetrizedGapModel>` | A Tomonaga–Luttinger liquid spectrum or a symmetrized EDC. |
| {class}`lmfit.models.ExpressionModel` | A formula such as `a * x + b`. The name in `f(…)` sets the independent variable. {guilabel}`Apply` rebuilds the model. |
| {guilabel}`From file` | A model saved with {func}`lmfit.model.save_model`. |

For the multipeak model, {guilabel}`Fermi-Dirac` applies the occupation
factor. {guilabel}`Convolve` includes instrumental broadening.
{guilabel}`Oversample` sets the sampling density for the convolution.

{guilabel}`Fit ×20` repeats the fit on **one curve**. Each fit starts with
the parameters from the preceding fit.

## Two-dimensional input

:::::{tab-set}

::::{tab-item} Setup

```{image} ../../../images/ftool_2d_setup_light.png
:align: center
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ftool_2d_setup_dark.png
:align: center
:class: only-dark
```

:::
::::

::::{tab-item} Fit

```{image} ../../../images/ftool_2d_fit_light.png
:align: center
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ftool_2d_fit_dark.png
:align: center
:class: only-dark
```

:::
::::

:::::

{guilabel}`Transpose` exchanges the fit and scan axes. The yellow line and
{guilabel}`Index` select the same curve. {guilabel}`Fill mode` controls how
a sequence starts each fit. See {ref}`how-to-gui-fit-stack-with-ftool` for
the choice of starting parameters.

## Updates in the Manager

Each ftool remembers the cut that opened it. {guilabel}`Refit after update`
repeats the fit when the input changes and the new data are compatible.

A parameter window keeps the parameter selected when it opened. Changing
the plot in ftool leaves that window unchanged. {guilabel}`Refresh` and
{guilabel}`Auto` read the latest completed fits. Curves without a fit give
missing values. A weighted fit of the parameter values requires at least one
point with a finite, positive standard error.

For a complete sequence with a supported model and common settings,
{guilabel}`Copy Full Code` uses {func}`erlab.analysis.fit.fit_parameter`
and {func}`erlab.analysis.fit.select_parameter`. For a partial sequence, the
Manager can ask for the name of the parameter table.
