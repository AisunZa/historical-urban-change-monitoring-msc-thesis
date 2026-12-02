# Private review notes — not for public release unchanged

Reviewed archive: Thesis_Research_Review_01.zip (109 files: 44 Python, 25 PNG, 23 CSV, 12 TXT, 4 PDF, 1 notebook). Static Python AST parsing passed for 43/44 scripts; `untitled6.py` has a syntax error at line 27. No scripts or notebook cells were executed. A simple credential-assignment pattern screen found no matches in the Python scripts; this is not a security or rights audit.

## Decisions and open issues

- Use the submitted thesis as the authority for thesis-reported results. Archive outputs are supporting materials and not automatically identical to the submitted figures.
- `statistical1/summary.csv` also reports 520, 1467 and 1839 buildings; Figure 4-14 shows a much higher series. This is a material mismatch in the archived versus thesis outputs, not a basis for a revised result. The portfolio includes the original thesis figure without substituting the CSV. `statistical1/summary.csv` reports mean height 4.808, 5.393 and 5.298 m; thesis Figure 4-15 has a different trajectory. The separate `DEM/verticality_summary.csv` reports another height/Gini series that differs from p. 130. Do not mix these analyses. `statistical3/sprawl_metrics.csv` differs slightly from the printed ENN values (1961 and 1990); use printed Table 4-2 in this portfolio.
- Two empty centrality-vs-verticality CSV files and incomplete Moran's I values are not headline results.
- The 1978 Metashape reports differ; verify which was used. The 1990 report contains one checkpoint, so the control-point RMSE should not be called independent accuracy.
- `best_model.py` and `predict_final.py` both load `final_model.keras`; their comments disagree on output count. The basic U-Net notebook is not the final training implementation. `accuracy.py` currently references a SAM prediction. Do not claim code regenerates the thesis scores.
- Check the exact final model training notebook or script, if retained. It is optional for an academic portfolio. No need to recreate it or share weights.
- Review data/source attributions, supervisor name spellings, and university/third-party rights before uploading. Keep the repository private until authorized. No new article or DOI is required.
