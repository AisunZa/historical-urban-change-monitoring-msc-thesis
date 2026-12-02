# GIS, urban morphology and statistical analysis

The thesis integrates building footprints and heights with spatial and socioeconomic indicators. Chapter 3 (pp. 42–65) defines building coverage ratio (BCR), built volume density (BVD), Gini index, Lorenz curves, CAGR, Euclidean nearest-neighbor distance (ENN), fractal dimension, Shannon entropy, patch density, sky-view factor and accessibility measures.

## Horizontal and vertical change

![Building count](../figures/building_count.png)
![Building area](../figures/building_area.png)

Thesis Figures 4-14 and 4-17 (pp. 104–105) show increasing counts and footprint area. The thesis reports BCR increasing from 1961 to 1978 and decreasing from 1978 to 1990 (pp. 109–111); its concluding prose also describes continuous growth, so this portfolio preserves the detailed period-specific finding rather than asserting uninterrupted growth.

![Coverage change](../figures/bcr_change_1961_1978.png)
![Volume change](../figures/volume_change_1961_1978.png)
![Later coverage change](../figures/bcr_change_1978_1990.png)

Figures 4-26 to 4-28 (pp. 110–111).

## Morphology metrics

The thesis Table 4-2 (p. 115) reports Shannon entropy, patch density, fractal dimension and ENN. The transcription in `results/thesis_morphology_table.csv` follows the printed table rather than silently substituting archived CSV numbers. Population and income inputs in this table are not interchangeable with the separate population-allocation analysis.

## Built-environment inequality and population

![Lorenz curves](../figures/lorenz_curves.png)

Figure 4-33 (p. 113). The archived Gini script uses building-level proxies, not measured household wealth or individual resource distribution.

![Estimated population per residential building](../figures/population_per_residential_building.png)

Figure 4-46 (p. 133). This is an estimated residential population allocation, not observed building-level occupancy.

## Accessibility and settlement dynamics

The thesis investigates walking and driving accessibility to urban points of interest and maps settlement patterns (pp. 118–132). These are modeled indicators, not independently observed travel behavior.

![Settlement dynamics](../figures/settlement_dynamics.png)

Figure 4-45 (p. 131).

## Interpretation and limitations

The study is a retrospective case study of one city at three time points. Historical images vary in quality, coverage and spatial resolution; historical reference data are limited. Some height estimates and spatial statistics depend on modeling choices and manual processing. Descriptive associations do not demonstrate causality. Archive scripts and numerical files have not been independently rerun. See thesis pp. 152–154.
