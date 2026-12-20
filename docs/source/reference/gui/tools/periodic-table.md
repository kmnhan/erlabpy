(guide-ptable)=

# Periodic table

Open {menuselection}`Apps --> Periodic Table` in the Manager to check
which elements could contribute to a core-level spectrum. Enter several
symbols separated by spaces, for example `Ti Se`, and select the combined
entry to compare the elements.

```{image} ../../../images/ptable_light.png
:align: center
:alt: Periodic table window in light mode
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ptable_dark.png
:align: center
:alt: Periodic table window in dark mode
:class: only-dark
```

:::

The table lists X-ray absorption edge energies. These give approximate
positions for core levels. Chemical shifts and sample charging can move
the measured photoemission peaks away from those values.

Enter the photon energy to display kinetic energies and mark the
photoionization cross sections at that energy. If the beam contains
higher harmonics, use {guilabel}`Harmonics up to` to check where their
peaks would appear.

To open the table independently, use {func}`erlab.interactive.ptable`
or `python -m erlab.interactive.ptable`.
