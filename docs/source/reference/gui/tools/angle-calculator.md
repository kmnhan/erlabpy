(guide-angle-calculator)=

# Angle calculator

To plan a cut through a Fermi surface pocket, open
{menuselection}`Apps --> Angle calculator` in ImageTool Manager.
You can also use {func}`erlab.interactive.angle_calculator` or
`python -m erlab.interactive.angle_calculator`.

## Angular coverage

In {guilabel}`Geometry`, set the analyzer configuration, sample
orientation and photon energy. Set the accessible ranges of $\alpha$
and $\beta$. Drag the line for the current cut in either view to see
which $\beta$ brings the slit across the pocket.

| Configuration | $\beta$ | Fixed sample angles |
| --- | --- | --- |
| Deflectors | Deflector angle | Polar and tilt |
| Vertical slit without deflectors | Polar angle | Tilt |
| Horizontal slit without deflectors | Tilt angle | Polar |

See {doc}`../../../explanation/momentum-conversion` for the angle
conventions.

## Brillouin zones and photon energy

Use {guilabel}`Lattice` to set the conventional cell parameters, centering
and rotation. The curves show where the measured constant-energy surface
intersects Brillouin zone boundaries. The surface can span a range of
$k_z$, so the curves depend on photon energy, binding energy and inner
potential.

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
You can copy pockets between the calculator and {ref}`ktool <guide-ktool>`.

(angle-calculator-reference-image)=

### Reference image

Use a PNG or JPEG of a momentum map. Set the center, rotation and
{guilabel}`Image width` in Å⁻¹. The image keeps its aspect ratio.
{guilabel}`Lock image` fixes the alignment. The Manager workspace saves
the image together with the geometry and pockets.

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
are allowed. Hiding the laser controls leaves active settings in effect.
Check the summary in the calculator.
