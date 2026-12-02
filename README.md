# 2D and 3D Urban Change Monitoring Using Historical Aerial Imagery and Deep Learning

**MSc Thesis Research Portfolio | University of Tehran | Photogrammetry Engineering | 2026**

This repository presents an illustrated English overview of my original master's thesis, including its scientific methodology, quantitative results, selected visualizations and representative Python implementations.

The research integrates historical aerial photogrammetry, deep learning, GIS, three-dimensional urban reconstruction and spatial statistical analysis to investigate urban development between 1961 and 1990.

The repository is intended for academic evaluation and research communication rather than as a fully reproducible software package.

## Research overview

The thesis investigates horizontal and vertical urban change in a study area in Casa Grande, Arizona, USA, using historical aerial imagery from 1961, 1978 and 1990. It combines historical photogrammetric reconstruction, deep learning-based building extraction, GIS and quantitative urban morphology analysis.

![Historical orthophoto](figures/orthophoto_1990.png)

*1990 georeferenced orthophoto, thesis Figure 3-4 (printed p. 27).*

## Workflow

```mermaid
flowchart TD
  A[Historical aerial imagery] --> B[Photogrammetric reconstruction]
  B --> C[Orthophotos and surface models]
  C --> D[Building segmentation and vectorization]
  C --> E[Terrain-normalized height estimation]
  D --> E
  D --> F[GIS and spatial indicators]
  E --> F
  F --> G[Urban change interpretation]
```

This English workflow is a simplified representation of thesis Chapter 3, not a new experiment.

## Selected research results

### Photogrammetry and building heights

![Digital surface model detail](figures/dsm_1990.png)

*Thesis Figure 3-6 (p. 27).* Metashape control-point residuals from the available reports are documented in [photogrammetry notes](docs/photogrammetry.md). Control-point fit is not independent positional accuracy.

### Building extraction

The thesis identifies Double Attention U-Net++ with ResNet50 and boundary-aware supervision as its selected model. The reported segmentation results are:

| Acquisition year | F1 | Overall accuracy | Boundary F1 |
|---|---:|---:|---:|
| 1961 | 0.751 | 96.42% | — |
| 1978 | 0.834 | 96.04% | 0.752 |

Source: thesis abstract and p. 139. These are thesis-reported results, not newly reproduced scores. A dash means not transcribed here, not zero.

![1978 building segmentation results](figures/segmentation_1978.png)

*Thesis Figure 4-9 (p. 99).* [1961 evaluation](figures/segmentation_1961.png) · [Segmentation notes](docs/segmentation.md)

### Urban morphology and change

![Building count](figures/building_count.png)

*Thesis Figure 4-14 (p. 104).* The thesis reports an increase in building count across the three acquisition periods. It uses GIS-derived building footprints, building heights and spatial indicators to examine expansion and densification.

![Building coverage ratio change](figures/bcr_change_1961_1978.png)

*Thesis Figure 4-26 (p. 110).* See [urban analysis](docs/urban_analysis.md) for spatial indicators, inequality and limitations.

## Explore the portfolio

| Section | Contents |
|---|---|
| [Photogrammetry](docs/photogrammetry.md) | Reconstruction, control-point error and report variants |
| [Building extraction](docs/segmentation.md) | Thesis model, evaluation and archived code status |
| [Urban analysis](docs/urban_analysis.md) | Morphology, statistical indicators and findings |
| [Figure index](docs/figure_index.md) | Selected figures with original page and figure numbers |
| [Numerical results](results/) | Thesis-transcribed metrics and separately labeled report residuals |
| [Archived code examples](code/README.md) | Selected original scripts; not rerun or packaged as a complete pipeline |
| [Private review notes](docs/private_review.md) | Outstanding provenance, rights and data discrepancies |

## Related research

A separate subsequent project extends the research direction toward cross-temporal building segmentation. Its implementations, experimental protocol and scores are distinct from the original MSc thesis: [GitHub](https://github.com/AisunZa/historical-building-segmentation) · [Zenodo](https://doi.org/10.5281/zenodo.24739718).

## Data availability and rights

Raw historical aerial imagery, GIS datasets, model weights, the complete thesis PDF and personal/administrative pages are not included. The thesis originality declaration (PDF p. 4) assigns rights to the College of Engineering, University of Tehran. Confirm authority to distribute figures, summaries and code, third-party data permissions, attribution and authorship before any public release. No license is granted by this private draft.
