# morphology_indicators.py
"""
Urban Morphology Indicators: FAR, BCR, Built Volume Density
- Computes per-building floor area and volume
- Aggregates to regular grid (default 250 m)
- Produces maps & change maps over time
- Writes summary conclusions to text file and prints them
"""

import os
import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import box

# ------------------------------
# Inputs
# ------------------------------
BUILDING_FILES = {
    "1961": "DEM/building_heights_1961.shp",
    "1978": "DEM/building_heights_1978.shp",
    "1990": "DEM/building_heights_1990.shp",
}
OUT_DIR = "report/statistical4"
os.makedirs(OUT_DIR, exist_ok=True)

GRID_SIZE = 250  # meters

# ------------------------------
# Helper: Create grid over extent
# ------------------------------
def make_grid(gdf, size=250):
    bounds = gdf.total_bounds  # xmin, ymin, xmax, ymax
    xmin, ymin, xmax, ymax = bounds
    rows = int(np.ceil((ymax - ymin) / size))
    cols = int(np.ceil((xmax - xmin) / size))
    polygons = []
    for i in range(cols):
        for j in range(rows):
            x1, y1 = xmin + i * size, ymin + j * size
            x2, y2 = x1 + size, y1 + size
            polygons.append(box(x1, y1, x2, y2))
    return gpd.GeoDataFrame({"geometry": polygons}, crs=gdf.crs)

# ------------------------------
# Step 1 — Per-building metrics
# ------------------------------
all_years = {}
for year, path in BUILDING_FILES.items():
    gdf = gpd.read_file(path).to_crs(epsg=32612)  # UTM 12N for area/volume

    gdf["floor_area"] = gdf["area"] * gdf["est_floors"]
    gdf["volume"] = gdf["area"] * gdf["mean_h"]

    out_path = f"DEM/building_morphology_{year}.shp"
    gdf.to_file(out_path)
    print(f"✅ Saved per-building morphology shapefile: {out_path}")

    all_years[year] = gdf

# ------------------------------
# Step 2 — Aggregate to grid
# ------------------------------
# Use union of extents
combined_extent = gpd.GeoDataFrame(pd.concat(all_years.values(), ignore_index=True), crs=list(all_years.values())[0].crs)
grid = make_grid(combined_extent, GRID_SIZE)

agg_dfs = {}
for year, gdf in all_years.items():
    join = gpd.overlay(grid, gdf, how="intersection")
    join["int_area"] = join.geometry.area
    join["bcr_part"] = join["int_area"]  # footprint portion inside grid
    join["floor_area_part"] = join["int_area"] * join["est_floors"]
    join["volume_part"] = join["int_area"] * join["mean_h"]

    agg = join.groupby(join.index).agg(
        footprint_area=("bcr_part", "sum"),
        floor_area=("floor_area_part", "sum"),
        volume=("volume_part", "sum"),
    )
    agg = agg.reindex(grid.index, fill_value=0)

    # Land area of each cell
    cell_area = grid.geometry.area.iloc[0]

    agg["FAR"] = agg["floor_area"] / cell_area
    agg["BCR"] = agg["footprint_area"] / cell_area
    agg["V_density"] = (agg["volume"] / cell_area) * 10000  # m³/ha

    agg_gdf = grid.copy()
    for col in ["FAR", "BCR", "V_density"]:
        agg_gdf[col] = agg[col].values

    agg_out = f"{OUT_DIR}/morphology_grid_{year}.shp"
    agg_gdf.to_file(agg_out)
    print(f"✅ Saved aggregated morphology grid: {agg_out}")

    agg_dfs[year] = agg_gdf

# ------------------------------
# Step 3 — Maps
# ------------------------------
def plot_grid(gdf, column, title, fname, cmap="viridis", vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(10, 8))
    gdf.plot(column=column, cmap=cmap, ax=ax, legend=True, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=14)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)

for year, gdf in agg_dfs.items():
    for col in ["FAR", "BCR", "V_density"]:
        plot_grid(gdf, col, f"{col} - {year}", f"{OUT_DIR}/{col}_{year}.png")

# Change maps
pairs = [("1961", "1978"), ("1978", "1990")]
for y0, y1 in pairs:
    df0, df1 = agg_dfs[y0], agg_dfs[y1]
    diff = df1.copy()
    for col in ["FAR", "BCR", "V_density"]:
        diff[col] = df1[col] - df0[col]
        plot_grid(diff, col, f"{col} Change {y0}→{y1}", f"{OUT_DIR}/{col}_change_{y0}_{y1}.png", cmap="bwr")

# ------------------------------
# Step 4 — Conclusions
# ------------------------------
def summarize_indicators(agg_dfs):
    summary = []
    for year, gdf in agg_dfs.items():
        summary.append({
            "year": year,
            "avg_FAR": gdf["FAR"].mean(),
            "avg_BCR": gdf["BCR"].mean(),
            "avg_V_density": gdf["V_density"].mean()
        })
    return pd.DataFrame(summary)

summary_df = summarize_indicators(agg_dfs)
summary_out = f"{OUT_DIR}/morphology_summary.csv"
summary_df.to_csv(summary_out, index=False)

conclusions = []
conclusions.append("### Urban Morphology Conclusions ###\n")
for i in range(1, len(summary_df)):
    prev, curr = summary_df.iloc[i-1], summary_df.iloc[i]
    y0, y1 = prev["year"], curr["year"]

    far_change = (curr["avg_FAR"] - prev["avg_FAR"]) / prev["avg_FAR"] * 100 if prev["avg_FAR"] > 0 else np.nan
    bcr_change = (curr["avg_BCR"] - prev["avg_BCR"]) / prev["avg_BCR"] * 100 if prev["avg_BCR"] > 0 else np.nan
    vd_change = (curr["avg_V_density"] - prev["avg_V_density"]) / prev["avg_V_density"] * 100 if prev["avg_V_density"] > 0 else np.nan

    conclusions.append(f"\n===== {y0} → {y1} =====")
    conclusions.append(f"• FAR: {prev['avg_FAR']:.3f} → {curr['avg_FAR']:.3f} ({far_change:.1f}%)")
    conclusions.append(f"• BCR: {prev['avg_BCR']:.3f} → {curr['avg_BCR']:.3f} ({bcr_change:.1f}%)")
    conclusions.append(f"• Built Volume Density: {prev['avg_V_density']:.1f} → {curr['avg_V_density']:.1f} ({vd_change:.1f}%)")

    if far_change > bcr_change:
        conclusions.append("➡️ Growth was primarily vertical (increasing floors/height).")
    elif bcr_change > far_change:
        conclusions.append("➡️ Growth was primarily horizontal (expanding footprints).")
    else:
        conclusions.append("➡️ Balanced horizontal + vertical growth.")

    if vd_change > 0:
        conclusions.append("📈 Built volume density increased, indicating intensification.")
    elif vd_change < 0:
        conclusions.append("📉 Built volume density declined, suggesting loss or demolition.")

# Save and print
concl_file = f"{OUT_DIR}/conclusions.txt"
with open(concl_file, "w", encoding="utf-8") as f:
    f.write("\n".join(conclusions))

print("\n".join(conclusions))
print(f"\n✅ Conclusions written to {concl_file}")
