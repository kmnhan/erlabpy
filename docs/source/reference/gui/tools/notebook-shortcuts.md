(interactive-misc-magics)=

# Notebook shortcuts

In IPython or Jupyter, load the extension once per kernel.

```ipython
%load_ext erlab.interactive
```

Use a two-dimensional gold reference for the Fermi edge tools, an
angular scan for momentum conversion and an energy–momentum cut for
a derivative or peak fit. For mesh removal, use a scan with `alpha` and `eV`
dimensions.

```ipython
%goldtool gold_reference
%restool gold_reference
%ktool --cmap viridis angular_scan
%meshtool angle_scan
%dtool cut
%ftool cut
```

`%ftool --model model cut` uses an lmfit model defined in the notebook.
For `%itool` and `%watch`, see {doc}`../../../how-to/gui/python-integration`.
