# Plotting the figures

| Figures | Files used for plotting | Code that writes them |
| --- | --- | --- |
| Traction, necking and inclusion | `fields.pvd` and the referenced `.vtu` files | [hct.py](../hct.py) |
| Traction strain product | `strain-product.pvd` and the referenced `.vtu` files for cycles 5, 15 and 20 | [measure.py](../measure.py) |

Run these commands from the repository root with Firedrake active and NumPy, SciPy, Matplotlib and VTK available. First generate the data in new run directories.

```bash
python hct.py --problem traction --mode paper --output-dir runs/plot-traction
python hct.py --problem necking --mode paper --output-dir runs/plot-necking
python hct.py --problem inclusion --output-dir runs/plot-inclusion
python measure.py --output-dir runs/plot-strain-product
```

Render the figures with [visualization/plot.py](../visualization/plot.py). Each PNG goes alongside its input file.

```bash
python visualization/plot.py traction runs/plot-traction/fields.pvd
python visualization/plot.py necking runs/plot-necking/fields.pvd
python visualization/plot.py inclusion runs/plot-inclusion/fields.pvd
python visualization/plot.py strain-product runs/plot-strain-product/strain-product.pvd
```
