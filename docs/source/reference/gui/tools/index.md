(interactive-misc-tools)=

# Interactive tools

Right-click a cut or profile in ImageTool to see which analysis tools
apply to it. For momentum conversion and mesh removal, open the
{guilabel}`View` menu.

| Tool | Purpose |
| --- | --- |
| {doc}`ktool` | Convert emission angles to momentum |
| {doc}`dtool` | Inspect band dispersion with derivatives or curvature |
| {doc}`dntool` | Denoise an angle–energy cut with a pretrained model |
| {doc}`goldtool` | Measure the Fermi edge as a function of emission angle and correct the energy scale |
| {doc}`ftool` | Fit one curve or follow a peak across a series of curves |
| {doc}`restool` | Estimate energy resolution from an averaged Fermi edge |
| {doc}`meshtool` | Inspect and remove the detector mesh pattern in fixed mode |
| {doc}`data-explorer` | Browse files, preview data and metadata, and open supported datasets |
| {doc}`periodic-table` | Inspect element data, absorption edges, masses, and photoionization cross sections |
| {doc}`angle-calculator` | Plan experiments by visualizing angular and momentum coverage |
| {doc}`bzplotter` | Create and export three-dimensional Brillouin-zone plots |
| {doc}`notebook-shortcuts` | Launch interactive tools with IPython and Jupyter line magics |

For a result opened from a managed tool, see
{ref}`imagetool-manager-refresh` to check which inputs it uses.

```{toctree}
:hidden: true
:maxdepth: 1

ktool
dtool
dntool
goldtool
ftool
restool
meshtool
data-explorer
periodic-table
angle-calculator
bzplotter
notebook-shortcuts
```
