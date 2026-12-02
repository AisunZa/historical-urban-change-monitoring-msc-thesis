# Archived implementation examples (private review)

These six original scripts are copied unchanged from `python codes/` in the thesis review ZIP. They are selected examples of methods, not a verified end-to-end reproduction. Do not execute them casually: several read local input data and write or overwrite derived outputs. Required inputs and software environments are not provided. Inclusion in any public repository remains subject to review and permission.

| Script | Demonstrated operation | Qualification |
|---|---|---|
| `best_model.py` | Grayscale patch inference, stitching, postprocessing, vectorization | Loads external Keras model; final architecture not established by script |
| `changes_dem.py` | Terrain-normalized building height extraction and height change | Requires original building polygons and elevation rasters |
| `statistical3.py` | Landscape and nearest-neighbor indicators | Archived CSV has small discrepancies with printed thesis table |
| `statistical4.py` | FAR, BCR and built volume per hectare on 250 m grid | Requires original height and footprint data |
| `statistical7.py` | Gini and Lorenz calculations | Building-level proxies, not household survey measurements |
| `statistical8.py` | Accessibility and settlement modeling | Model-based estimates; not independently verified |

The final training source and exact thesis evaluation configuration have not been established. Additional archived scripts are intentionally excluded from this first portfolio draft.
