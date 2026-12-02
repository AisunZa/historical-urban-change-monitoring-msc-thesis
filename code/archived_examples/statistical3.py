# statistical3.py
"""
Urban Sprawl Metrics Analysis with Interpretations
- Quantifies horizontal expansion & fragmentation using entropy, fractal metrics
- Writes interpretations to text file
- Requires pylandstats, rasterio, geopandas
"""

import os
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
import pylandstats as pls
import pandas as pd
from scipy.stats import entropy as shannon_entropy
import matplotlib.pyplot as plt

# ------------------------------
# Global style (font size 20 everywhere)
# ------------------------------
plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 20
})

# ------------------------------
# Inputs
# ------------------------------
BUILDING_FILES = {
    "1961": "DEM/building_heights_1961.shp",
    "1978": "DEM/building_heights_1978.shp",
    "1990": "DEM/building_heights_1990.shp",
}

CENSUS_POP = {
    "1961": 5045,
    "1978": 14084,
    "1990": 19082,
}

INCOME_1989 = {
    "1961": 7141,
    "1978": 13744,
    "1990": 21301,
}

OUT_DIR = "report/statistical3"
os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------
# Rasterize building footprints
# ------------------------------
def rasterize_buildings(gdf, resolution=30):
    """Rasterize building polygons into binary raster (1=urban, 0=non-urban)."""
    bounds = gdf.total_bounds  # [minx, miny, maxx, maxy]
    width = int((bounds[2] - bounds[0]) / resolution)
    height = int((bounds[3] - bounds[1]) / resolution)
    transform = rasterio.transform.from_origin(bounds[0], bounds[3], resolution, resolution)

    raster = rasterize(
        [(geom, 1) for geom in gdf.geometry],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype="uint8"
    )
    return raster, transform

# ------------------------------
# Sprawl metrics per year
# ------------------------------
metrics = []

for year, shp in BUILDING_FILES.items():
    gdf = gpd.read_file(shp).to_crs(epsg=32612)  # UTM for meters
    raster, transform = rasterize_buildings(gdf, resolution=30)

    # Shannon entropy (distribution of built-up pixels)
    counts = np.bincount(raster.flatten())
    probs = counts / counts.sum()
    shannon = shannon_entropy(probs, base=2)

    # pylandstats metrics
    ls = pls.Landscape(raster, res=(30, 30))
    class_df = ls.compute_class_metrics_df()

    patch_density = class_df.loc[1, "patch_density"]
    edge_density = class_df.loc[1, "edge_density"]
    fractal_dim  = class_df.loc[1, "fractal_dimension_am"]
    enn          = class_df.loc[1, "euclidean_nearest_neighbor_mn"]

    metrics.append({
        "year": int(year),
        "entropy": shannon,
        "patch_density": patch_density,
        "edge_density": edge_density,
        "fractal_dim": fractal_dim,
        "enn_mean": enn,
        "population": CENSUS_POP[year],
        "income_1989": INCOME_1989[year],
    })

df_metrics = pd.DataFrame(metrics).sort_values("year")
df_metrics.to_csv(f"{OUT_DIR}/sprawl_metrics.csv", index=False)
print(df_metrics)

# ------------------------------
# Plot trajectories
# ------------------------------
fig, ax = plt.subplots(figsize=(10,7))
for col in ["entropy", "patch_density", "edge_density", "fractal_dim", "enn_mean"]:
    ax.plot(df_metrics["year"], df_metrics[col], marker="o", label=col)

ax.set_title("Urban Sprawl Metrics Over Time")
ax.set_xlabel("Year")
ax.set_ylabel("Metric Value")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/sprawl_metrics_timeseries.png", dpi=300)

# ------------------------------
# Correlation with population/income
# ------------------------------
corr = df_metrics.corr(numeric_only=True)
print("\nCorrelation matrix:\n", corr)

plt.figure(figsize=(10,7))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
plt.yticks(range(len(corr)), corr.columns)
plt.title("Correlation Matrix (Sprawl vs Socioeconomic)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/sprawl_correlation.png", dpi=300)

# ------------------------------
# Save outputs & interpretations
# ------------------------------

out_text = []

out_text.append("### Urban Sprawl Metrics Table\n")
out_text.append(df_metrics.to_string(index=False))

out_text.append("\n\n### Correlation Matrix\n")
out_text.append(corr.to_string())

out_text.append("\n\n### Sprawl Metrics Interpretations\n")

for i in range(1, len(df_metrics)):
    prev, curr = df_metrics.iloc[i-1], df_metrics.iloc[i]
    y0, y1 = prev["year"], curr["year"]

    out_text.append(f"\n===== {y0} → {y1} =====")

    # Entropy
    if curr["entropy"] > prev["entropy"]:
        out_text.append("📈 Entropy increased → built-up became more dispersed (sprawl).")
        print("📈 Entropy increased → built-up became more dispersed (sprawl).")
    else:
        out_text.append("📉 Entropy decreased → development became more compact.")
        print("📉 Entropy decreased → development became more compact.")

    # Patch density
    if curr["patch_density"] > prev["patch_density"]:
        out_text.append("🏘️ Patch density increased → more fragmented building clusters.")
        print("🏘️ Patch density increased → more fragmented building clusters.")
    else:
        out_text.append("🏢 Patch density decreased → consolidation of urban footprint.")
        print("🏢 Patch density decreased → consolidation of urban footprint.")

    # Edge density
    if curr["edge_density"] > prev["edge_density"]:
        out_text.append("🔀 Edge density increased → irregular, sprawling growth.")
        print("🔀 Edge density increased → irregular, sprawling growth.")
    else:
        out_text.append("➖ Edge density decreased → smoother, consolidated shapes.")
        print("➖ Edge density decreased → smoother, consolidated shapes.")

    # Fractal dimension
    if curr["fractal_dim"] > prev["fractal_dim"]:
        out_text.append("🌐 Fractal dimension increased → building shapes became more complex.")
        print("🌐 Fractal dimension increased → building shapes became more complex.")
    else:
        out_text.append("🔲 Fractal dimension decreased → simpler, more regular footprints.")
        print("🔲 Fractal dimension decreased → simpler, more regular footprints.")

    # Nearest-neighbor
    if curr["enn_mean"] > prev["enn_mean"]:
        out_text.append("📏 ENN increased → buildings spaced farther apart (sprawl).")
        print("📏 ENN increased → buildings spaced farther apart (sprawl).")

    else:
        out_text.append("📏 ENN decreased → buildings closer together (densification).")
        print("📏 ENN decreased → buildings closer together (densification).")

    # Socioeconomic interpretation
    if curr["population"] > prev["population"]:
        if curr["income_1989"] > prev["income_1989"]:
            out_text.append("💡 Population and income rose together — expansion supported by resources and modernization.")
            print("💡 Population and income rose together — expansion supported by resources and modernization.")
        else:
            out_text.append("⚠️ Population grew but income stagnated — risk of overcrowding or low-quality sprawl.")
            print("⚠️ Population grew but income stagnated — risk of overcrowding or low-quality sprawl.")
    else:
        out_text.append("ℹ️ Population stable or declined — sprawl changes driven by other factors (e.g., land policy).")
        print("ℹ️ Population stable or declined — sprawl changes driven by other factors (e.g., land policy).")

# Save everything
with open(f"{OUT_DIR}/sprawl_conclusions.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out_text))

with open(f"{OUT_DIR}/sprawl_conclusions.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out_text))


print("\n✅ Sprawl analysis complete. Full results saved in", f"{OUT_DIR}/sprawl_conclusions.txt")
