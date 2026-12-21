(guide-angle-calculator)=

# Angle calculator

Use the angle calculator to choose angles and photon energies for a
region of momentum space. In the Manager, choose
{menuselection}`Apps --> Angle calculator`. In Python, use
{func}`erlab.interactive.angle_calculator`.

```python
import erlab.interactive as eri

eri.angle_calculator()
```

It can also be started from the terminal with `python -m erlab.interactive.angle_calculator`.

## Geometry

In {guilabel}`Geometry`, set the analyzer configuration, sample orientation,
and photon energy. Set the range of $\alpha$ along the slit. The angle
that varies across a map depends on the analyzer configuration. Set the
range of $\beta$ for the corresponding deflector or sample rotation.

| Configuration | $\beta$ | Fixed sample angles |
| --- | --- | --- |
| With deflectors | Deflector angle | Polar and tilt |
| Vertical slit without deflectors | Polar angle | Tilt |
| Horizontal slit without deflectors | Tilt angle | Polar |

Drag the line representing the current cut in either view to select
$\beta$. See {doc}`../../../explanation/momentum-conversion` for the
angle conventions.

## Brillouin zones

Use {guilabel}`Lattice` to set the conventional cell parameters and
centering. A positive {guilabel}`Lattice rotation` turns the reciprocal
lattice from $+k_x$ toward $+k_y$ about $k_z$.

The curves show where the measured constant-energy surface intersects
Brillouin zone boundaries. This surface can span a range of $k_z$, so
the curves depend on photon energy, binding energy, and inner potential.

## Photon energy coverage

{guilabel}`Show α–kz plot` displays the coverage at the current $\beta$.
Drag the curve for the current photon energy to change $h\nu$.

(angle-calculator-overlays)=

## Overlays

An overlay stays fixed in $k_x$ and $k_y$. The angle view shows where
the feature would appear at the selected geometry and photon energy.

(angle-calculator-pockets)=

### Pockets

In {guilabel}`Overlays`, add an ellipse and adjust its center, radii
and orientation. {guilabel}`Apply point group` draws symmetry-related
pockets about the origin. {guilabel}`Mirror axis` sets the reflection
direction in degrees.

The calculator repeats pockets in the visible reciprocal cells even
with zone boundaries hidden. The model ignores dispersion along $k_z$.
Use {guilabel}`Copy` and {guilabel}`Paste` in the pocket list to transfer
pockets between the calculator and {ref}`ktool <guide-ktool>`.

(angle-calculator-reference-image)=

### Reference image

Open a PNG or JPEG image that shows band contours in momentum space and set its center,
{guilabel}`Image width` in Å⁻¹, and rotation in momentum space. Scaling preserves the
aspect ratio. Reduce {guilabel}`Opacity` to see the data underneath. After alignment,
enable {guilabel}`Lock image` to prevent accidental dragging.

(angle-calculator-laser-mode)=

## Laser ARPES mode

Enable {guilabel}`Laser ARPES mode` in the angle calculator settings
to show the sample work function in new windows. {guilabel}`Show sample
escape limit` marks the maximum in-plane momentum allowed by the
kinetic energy at the sample surface.

(angle-calculator-parallel-plate)=

### Parallel-plate correction

The sample and analyzer can have different work functions. Even at zero
applied bias, the resulting potential difference can alter the electron
trajectories. {guilabel}`Parallel-plate correction` assumes a uniform
field between parallel planes and a position-limit lens response. In
this limit the reported angle depends on where the electron enters the
analyzer {cite}`Gauthier2021,Miao2026`.

The sample normal must align with the analyzer axis. Nonzero polar or
tilt angles disable the correction. Azimuthal rotation and deflection
are allowed.

## Saved settings

Use {menuselection}`Edit --> Undo` and {menuselection}`Edit --> Redo` for geometry,
lattice, and overlay edits. A completed drag is one Undo step.

The Manager keeps the calculator settings when you close the window.
A workspace stores the settings, pockets, and reference image together.
New windows use the defaults in {guilabel}`Angle calculator` settings
and the saved ktool lattice settings.

Hiding the laser controls leaves active settings in effect. The calculator
shows a read-only summary.
