# Inequality of the Built Environment (Lorenz/Gini)
# - Computes Lorenz curves and Gini coefficients for:
#   (a) floor area per capita, (b) built volume per capita, (c) building height
# - Compares across 1961, 1978, 1990
# - Saves figures + summary CSV for integration with statistical1

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from typing import Dict, List

# ------------------------------
# Inputs
# ------------------------------
BUILDING_HEIGHT_FILES: Dict[str, str] = {
    "1961": "DEM/building_heights_1961.shp",
    "1978": "DEM/building_heights_1978.shp",
    "1990": "DEM/building_heights_1990.shp",
}
CENSUS_POP: Dict[str, int] = {
    "1961": 5045,
    "1978": 14084,
    "1990": 19082,
}

OUT_DIR = "report/statistical7"
os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------
# Helper functions
# ------------------------------
def gini_coefficient(x: np.ndarray) -> float:
    """Compute Gini coefficient."""
    x = np.array(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan
    x = np.sort(x)
    n = len(x)
    cumx = np.cumsum(x)
    return (n + 1 - 2 * np.sum(cumx) / cumx[-1]) / n

def lorenz_curve(x: np.ndarray):
    """Compute Lorenz curve points."""
    x = np.array(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.array([0,1]), np.array([0,1])
    x = np.sort(x)
    cumx = np.cumsum(x)
    lorenz = np.insert(cumx / cumx[-1], 0, 0)
    return np.linspace(0, 1, len(lorenz)), lorenz

# ------------------------------
# Analysis
# ------------------------------
results: List[Dict[str, float]] = []

plt.figure(figsize=(15, 5))

for i, (year, shp_path) in enumerate(BUILDING_HEIGHT_FILES.items()):
    gdf = gpd.read_file(shp_path)
    pop = CENSUS_POP[year]

    # Compute per-building metrics
    floor_area = gdf["area"] * gdf["est_floors"]   # m² floor
    built_volume = gdf["area"] * gdf["mean_h"]     # m³
    height = gdf["mean_h"]

    # Per capita distribution (divide each building’s metric by total population)
    # -> proxy: assume population spread evenly across buildings
    fa_pc = floor_area / pop
    bv_pc = built_volume / pop
    h = height  # keep as is

    metrics = {
        "Floor Area per Capita": fa_pc,
        "Built Volume per Capita": bv_pc,
        "Building Height": h,
    }

    for j, (metric, values) in enumerate(metrics.items()):
        gini = gini_coefficient(values)
        results.append({"year": int(year), "metric": metric, "gini": gini})

        x_lor, y_lor = lorenz_curve(values)
        plt.subplot(1, 3, j+1)
        plt.plot(x_lor, y_lor, label=f"{year} (G={gini:.2f})")
        plt.plot([0,1],[0,1],"k--",alpha=0.5)
        plt.title(metric)
        plt.xlabel("Cumulative share of buildings")
        plt.ylabel("Cumulative share of stock")
        plt.legend()

plt.suptitle("Lorenz Curves: Built Environment Inequality")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/lorenz_curves.png", dpi=300)
plt.show()

# Save Gini summary
df_results = pd.DataFrame(results)
df_results.to_csv(f"{OUT_DIR}/gini_summary.csv", index=False)
print("\n=== Gini Coefficients ===")
print(df_results.pivot(index="year", columns="metric", values="gini").round(3))


# ------------------------------
# Interpretation of trends
# ------------------------------
interpret_lines: List[str] = []
interpret_lines.append("### Inequality of the Built Environment — Interpretations\n")

for metric in df_results["metric"].unique():
    sub = df_results[df_results["metric"] == metric].set_index("year").sort_index()
    vals = sub["gini"].round(3).to_dict()

    interpret_lines.append(f"\n**{metric}**")
    for y, g in vals.items():
        interpret_lines.append(f"  - {y}: Gini = {g:.3f}")

    years = sorted(vals.keys())
    if len(years) >= 2:
        for i in range(len(years)-1):
            y0, y1 = years[i], years[i+1]
            g0, g1 = vals[y0], vals[y1]
            change = g1 - g0

            if change > 0.02:
                interpret_lines.append(
                    f"  📈 From {y0} to {y1}, inequality increased "
                    f"(Gini {g0:.2f} → {g1:.2f}). "
                    f"This means growth was concentrated in a few dominant buildings, "
                    f"rather than spreading evenly."
                )
            elif change < -0.02:
                interpret_lines.append(
                    f"  📉 From {y0} to {y1}, inequality decreased "
                    f"(Gini {g0:.2f} → {g1:.2f}). "
                    f"This suggests more balanced development, "
                    f"with smaller and medium-sized buildings contributing more evenly."
                )
            else:
                interpret_lines.append(
                    f"  ➖ From {y0} to {y1}, inequality was stable "
                    f"(Gini {g0:.2f} → {g1:.2f}). "
                    f"Growth did not strongly favor either a few blocks or broad diffusion."
                )

    # High/low level interpretation depending on final Gini
    last_year = years[-1]
    g_last = vals[last_year]
    if g_last >= 0.4:
        interpret_lines.append(
            f"  ⚠️ By {last_year}, inequality in {metric.lower()} was high (Gini ~{g_last:.2f}). "
            f"A few sites dominate the city’s built environment."
        )
    elif g_last <= 0.2:
        interpret_lines.append(
            f"  ✅ By {last_year}, inequality in {metric.lower()} was low (Gini ~{g_last:.2f}). "
            f"Most buildings contribute relatively equally."
        )
    else:
        interpret_lines.append(
            f"  ℹ️ By {last_year}, inequality in {metric.lower()} was moderate (Gini ~{g_last:.2f}). "
            f"There are some dominant buildings, but many smaller ones still play a role."
        )

# Save interpretation
with open(f"{OUT_DIR}/conclusions.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(interpret_lines))
