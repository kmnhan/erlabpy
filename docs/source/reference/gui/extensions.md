(imagetool-manager-extensions)=

# Manager extensions

A registered Python script can supply analysis routines, file loaders
or both. The functions remain callable from Python. See
{doc}`../../how-to/gui/extensions` for a working example.

## Function signatures

| Decorator | Required first argument | Return type | Where it appears |
| --- | --- | --- | --- |
| {func}`~erlab.extensions.routine` | {class}`xarray.DataArray` | {class}`xarray.DataArray` | {guilabel}`Extensions` menu |
| {func}`~erlab.extensions.loader` | {class}`pathlib.Path` | {class}`xarray.DataArray`, {class}`xarray.Dataset`, {class}`xarray.DataTree` or a union of these | File dialogs and Data Explorer |

Use a synchronous function with a required positional input. Annotate
all parameters and the return type. Each remaining parameter must accept
a keyword argument. Variable argument lists (`*args` and `**kwargs`)
are unsupported. The function name `erlab` is reserved. File loaders
also reserve the parameters `loader_extensions` and `without_values`.

A routine must leave its input unchanged. The Manager makes NumPy
values and coordinates read-only. A loader can declare suffixes with or
without the leading period.

## Parameter controls

The Manager uses the annotations after the first argument to construct
the dialog.

| Annotation | Control |
| --- | --- |
| `bool` | Check box |
| `int` or `float` | Integer or floating-point field |
| `str` or {class}`pathlib.Path` | Text or path field |
| {data}`typing.Literal` or {class}`enum.Enum` | Choice of the declared values |
| Optional type such as `float \| None` | The same control with a `None` state |

Choices can be Boolean, integer, finite floating-point or string
values. Defaults must match their annotations. Only an optional
parameter accepts `None`.

## Script identity and approval

The file name identifies a script. Names must be unique even when case
is ignored. The function name identifies a routine or loader within
the script unless the decorator supplies an explicit `id`.

A recorded operation also identifies the approved file contents.
A moved file must match those contents. An edited file needs a new
review. Changing the script cannot change the source recorded for an
earlier operation.

The {guilabel}`Workspace embedding` setting controls which files travel with a workspace.

| Value | Source stored in the workspace |
| --- | --- |
| {guilabel}`Embed when referenced` | Scripts required by recorded workspace operations. This is the default. |
| {guilabel}`Always embed` | The script, even when no saved operation uses it. |
| {guilabel}`Never embed` | No copy of the script. Recovery depends on the external file. |

The Manager uses a registered file to run the script. You can
{ref}`recover a local copy <how-to-gui-recover-extension>` from a
workspace that includes the source.

## Python environment

Install dependencies in the environment that starts the Manager.
The standalone application has only its bundled packages. Put shared
modules in an installed package. The script directory is outside the
Manager's import path unless configured separately.

The Manager runs analysis routines in a separate Python process with
the xarray settings recorded when you started the operation. The first
call can take longer while the process starts. See {mod}`erlab.extensions`
for the Python interface.
