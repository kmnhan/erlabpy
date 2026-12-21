(guide-ptable)=

# Periodic table

```{image} ../../../images/ptable_light.png
:align: center
:alt: Selected elements with their absorption edges and photoionization cross sections
:class: only-light
```

:::{only} format_html

```{image} ../../../images/ptable_dark.png
:align: center
:alt: Selected elements with their absorption edges and photoionization cross sections
:class: only-dark
```

:::

Open {menuselection}`Apps --> Periodic Table` in the Manager
({kbd}`Ctrl+Shift+P`) to look up electron configurations, atomic masses,
X-ray absorption edges, and photoionization cross sections.

Enter several element symbols separated by spaces or commas and select
the combined entry to compare them. You can also hold {kbd}`Ctrl`
({kbd}`⌘` on macOS) and click elements to add or remove them.

The table lists X-ray absorption edge energies. These give approximate
positions for core levels. Chemical shifts and sample charging can move
the measured photoemission peaks away from those values.

Enter the photon energy to display kinetic energies and mark the
photoionization cross sections at that energy. If the beam contains
higher harmonics, use {guilabel}`Harmonics up to` to check where their
peaks would appear.

To open the table independently, use {func}`erlab.interactive.ptable`
or `python -m erlab.interactive.ptable`.

```python
import erlab.interactive as eri

eri.ptable()
```
