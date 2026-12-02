import geopandas as gpd
import rasterio
import rasterio.mask
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from shapely.geometry import mapping
from tqdm import tqdm
from matplotlib import cm
from matplotlib.colors import Normalize
import imageio

# ==============================
# File paths
# ==============================
building_files = {
    "1961": "prediction/ortho1961_final.shp",
    "1978": "prediction/ortho1978_final.shp",
    "1990": "prediction/ortho1990_final.shp"
}
dem_files = {
    "1961": "DEM/dem1961.tif",
    "1978": "DEM/dem1978.tif",
    "1990": "DEM/dem1990.tif"
}
dtm_path = "DEM/DEM_clip.tif"   # <-- DTM (bare earth)

# Ensure output folders exist
os.makedirs("DEM", exist_ok=True)
os.makedirs("report", exist_ok=True)

# Load ortho image just to get extent + CRS for plotting
ortho_path = 'ortho/ortho1961_Clip.tif'
with rasterio.open(ortho_path) as src:
    ortho_extent = src.bounds
    ortho_crs = src.crs

# ==============================
# Helpers
# ==============================
def _clean_nodata(arr, nodata):
    """Return a 1D numpy array with NoData removed."""
    a = arr.astype("float64")
    a = a[np.isfinite(a)]  # drop inf/nan first
    if nodata is not None and np.isfinite(nodata):
        a = a[a != nodata]
    return a

# ==============================
# Function: extract DEM–DTM stats (building-only height)
# ==============================
def extract_building_heights_with_dtm(buildings_gdf, dem_path, dtm_path, year):
    heights = []
    with rasterio.open(dem_path) as dem_src, rasterio.open(dtm_path) as dtm_src:
        # Reproject buildings to DEM CRS
        buildings = buildings_gdf.to_crs(dem_src.crs)

        for _, row in tqdm(buildings.iterrows(), total=len(buildings), desc=f"Processing {year}"):
            geom = [mapping(row['geometry'])]
            try:
                # DEM clip
                dem_img, _ = rasterio.mask.mask(dem_src, geom, crop=True)
                dem_data = _clean_nodata(dem_img[0], dem_src.nodata)

                # DTM clip
                dtm_img, _ = rasterio.mask.mask(dtm_src, geom, crop=True)
                dtm_data = _clean_nodata(dtm_img[0], dtm_src.nodata)

                if dem_data.size > 0 and dtm_data.size > 0:
                    mean_dem = float(np.mean(dem_data))
                    max_dem  = float(np.max(dem_data))
                    min_dem  = float(np.min(dem_data))

                    mean_dtm = float(np.mean(dtm_data))
                    max_dtm  = float(np.max(dtm_data))
                    min_dtm  = float(np.min(dtm_data))

                    mean_h = mean_dem - mean_dtm  # building-only height
                    max_h  = max_dem - max_dtm
                    min_h  = min_dem - min_dtm
                else:
                    mean_dem = max_dem = min_dem = np.nan
                    mean_dtm = max_dtm = min_dtm = np.nan
                    mean_h = max_h = min_h = np.nan

                heights.append({
                    "geometry": row['geometry'],
                    "mean_dem": mean_dem,
                    "max_dem": max_dem,
                    "min_dem": min_dem,
                    "mean_dtm": mean_dtm,
                    "max_dtm": max_dtm,
                    "min_dtm": min_dtm,
                    "mean_h": mean_h,  # DEM - DTM
                    "max_h": max_h,    # optional diagnostics
                    "min_h": min_h,    # optional diagnostics
                    "year": year
                })

            except Exception as e:
                print(f"⚠️ Failed geometry: {e}")
                heights.append({
                    "geometry": row['geometry'],
                    "mean_dem": np.nan, "max_dem": np.nan, "min_dem": np.nan,
                    "mean_dtm": np.nan, "max_dtm": np.nan, "min_dtm": np.nan,
                    "mean_h": np.nan, "max_h": np.nan, "min_h": np.nan,
                    "year": year
                })
    return gpd.GeoDataFrame(heights, crs=buildings.crs)

# ==============================
# Step 1: Extract + enrich
# ==============================
all_years_heights = []

for year in ["1961", "1978", "1990"]:
    buildings = gpd.read_file(building_files[year])
    dem_path = dem_files[year]

    heights_gdf = extract_building_heights_with_dtm(buildings, dem_path, dtm_path, year)

    # --- Add enrichment columns ---
    heights_gdf["id"] = [f"{year}_{i}" for i in range(len(heights_gdf))]

    # ✅ Reproject to UTM Zone 12N (Casa Grande, AZ) for correct area in m²
    heights_proj = heights_gdf.to_crs(epsg=32612)
    heights_gdf["area"] = heights_proj.geometry.area

    # Floors from building-only height
    heights_gdf["est_floors"] = heights_gdf["mean_h"].apply(
        lambda h: int(np.floor(h / 2.8)) if pd.notnull(h) else np.nan
    )

    # Height classes from building-only height
    bins = [0, 5, 10, 20, 40, 80, 200]
    labels = ["1–5m", "5–10m", "10–20m", "20–40m", "40–80m", "80m+"]
    heights_gdf["h_class"] = pd.cut(heights_gdf["mean_h"], bins=bins, labels=labels)

    out_path = f"DEM/building_heights_{year}.shp"
    heights_gdf.to_file(out_path)
    print(f"✅ Saved enriched shapefile: {out_path}")

    all_years_heights.append(heights_gdf)

for year in [1961, 1978, 1990]:
    path = f"DEM/building_heights_{year}.shp"
    gdf = gpd.read_file(path)

    # remove ground-level (non-buildings)
    gdf = gdf[gdf["mean_h"] > 0].copy()

    print(f"{year}: {len(gdf)} valid buildings remain after filtering.")

    # overwrite or save cleaned version
    gdf.to_file(path, driver="ESRI Shapefile")



# ==============================
# Step 2: Combine
# ==============================
combined = pd.concat(all_years_heights, ignore_index=True)
combined.to_file("DEM/building_heights_all_years.shp")
print("✅ Saved DEM/building_heights_all_years.shp")

# ==============================
# Step 3: Plot building outlines
# ==============================
for heights_gdf in all_years_heights:
    year = heights_gdf['year'].iloc[0]
    heights_plot = heights_gdf.to_crs(ortho_crs)

    fig, ax = plt.subplots(figsize=(12, 10))
    heights_plot.plot(ax=ax, facecolor='none', edgecolor='red', linewidth=0.6)
    ax.set_title(f"Buildings Used for DEM Clipping - {year}", fontsize=16)
    ax.set_xlim(ortho_extent.left, ortho_extent.right)
    ax.set_ylim(ortho_extent.bottom, ortho_extent.top)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.tight_layout()
    plt.savefig(f"report/building_heights_{year}.png", dpi=300)
    plt.close()

# ==============================
# Step 4: Floor change calculation (uses mean_h)
# ==============================
def calculate_floors(df_old, df_new, year_pair):
    # explicit suffixes to avoid ambiguity
    joined = gpd.sjoin(df_new, df_old, how="inner", predicate="intersects",
                       lsuffix="left", rsuffix="right")

    # Building-only height difference (new - old)
    joined["height_diff"] = joined["mean_h_left"] - joined["mean_h_right"]

    # Convert to floor change (2.8 m per floor; ignore <1 floor)
    joined["floor_chng"] = joined["height_diff"].apply(
        lambda x: int(np.floor(x / 2.8)) if pd.notnull(x) and abs(x) >= 2.8 else 0
    )
    joined["year"] = year_pair[1]

    return joined[["geometry", "floor_chng", "year"]]

heights_1961, heights_1978, heights_1990 = all_years_heights
floor_diff_61_78 = calculate_floors(heights_1961, heights_1978, ("1961", "1978"))
floor_diff_78_90 = calculate_floors(heights_1978, heights_1990, ("1978", "1990"))

floor_diff_61_78.to_file("DEM/floor_changes_1961_1978.shp")
floor_diff_78_90.to_file("DEM/floor_changes_1978_1990.shp")
print("✅ Saved floor change shapefiles")

# ==============================
# Step 5: Plot floor changes
# ==============================
def plot_floor_chng(gdf, year, filename):
    fig, ax = plt.subplots(figsize=(10, 10))
    gdf.plot(ax=ax, column='floor_chng', cmap='bwr', legend=True,
             edgecolor='k', linewidth=0.2, vmin=-3, vmax=3)
    ax.set_title(f'Floor Changes up to {year} (+/-)', fontsize=14)
    plt.axis('off')
    plt.savefig(filename, dpi=300)
    plt.close()

plot_floor_chng(floor_diff_61_78, "1978", "report/floor_changes_1978.png")
plot_floor_chng(floor_diff_78_90, "1990", "report/floor_changes_1990.png")

# ==============================
# Step 6: Time series avg building-only height
# ==============================
def plot_time_series(all_gdfs):
    years, avg_heights = [], []
    for gdf in all_gdfs:
        year = gdf['year'].iloc[0]
        years.append(int(year))
        avg_heights.append(gdf['mean_h'].mean())

    plt.figure(figsize=(10,6))
    plt.plot(years, avg_heights, marker='o')
    plt.title('Average Building (DEM–DTM) Height Over Time')
    plt.xlabel('Year')
    plt.ylabel('Average Height (m)')
    plt.grid(True)
    plt.savefig("report/avg_building_height_timeseries.png", dpi=300)
    plt.close()

plot_time_series(all_years_heights)

# ==============================
# Step 7: Maps colored by mean building-only height
# ==============================
for gdf in all_years_heights:
    year = gdf['year'].iloc[0]
    fig, ax = plt.subplots(figsize=(10,10))
    gdf.to_crs(ortho_crs).plot(column='mean_h', ax=ax, cmap='viridis',
                               legend=True, edgecolor='k', linewidth=0.2)
    ax.set_title(f"Building Mean Heights (DEM–DTM) - {year}")
    plt.axis('off')
    plt.savefig(f"report/mean_h_map_{year}.png", dpi=300)
    plt.close()

# ==============================
# Step 8: Create GIFs
# ==============================
def create_gif(image_paths, output_path):
    images = [imageio.imread(p) for p in image_paths]
    imageio.mimsave(output_path, images, duration=1.5)

create_gif([
    "report/mean_h_map_1961.png",
    "report/mean_h_map_1978.png",
    "report/mean_h_map_1990.png"
], "report/building_heights_timelapse.gif")

create_gif([
    "report/floor_changes_1978.png",
    "report/floor_changes_1990.png"
], "report/floor_changes_timelapse.gif")

# ==============================
# Step 9: Summaries
# ==============================
def summarize_floor_changes(gdf, from_year, to_year):
    increased = (gdf["floor_chng"] > 0).sum()
    decreased = (gdf["floor_chng"] < 0).sum()
    unchanged = (gdf["floor_chng"] == 0).sum()
    total = len(gdf)

    print(f"\n📈 Floor change summary from {from_year} to {to_year}:")
    print(f"  🔼 Increased floors: {increased}")
    print(f"  🔽 Decreased floors: {decreased}")
    print(f"  ➖ Unchanged floors: {unchanged}")
    print(f"  🏠 Total buildings analyzed: {total}")

    return {
        "from_year": from_year,
        "to_year": to_year,
        "increased": increased,
        "decreased": decreased,
        "unchanged": unchanged,
        "total": total
    }

def summarize_year_stats(gdf, year):
    avg_height = gdf["mean_h"].mean()
    avg_floors = gdf["est_floors"].mean()
    total_area = gdf["area"].sum()
    count_classes = gdf["h_class"].value_counts()

    print(f"\n📊 Year {year} summary:")
    print(f"  🏗️ Average height (DEM–DTM): {avg_height:.2f} m")
    print(f"  🏢 Average estimated floors: {avg_floors:.2f}")
    print(f"  📐 Total area area: {total_area:.2f} m²")
    print("  Height class distribution:")
    print(count_classes)

summary_61_78 = summarize_floor_changes(floor_diff_61_78, "1961", "1978")
summary_78_90 = summarize_floor_changes(floor_diff_78_90, "1978", "1990")

for gdf in all_years_heights:
    year = gdf['year'].iloc[0]
    summarize_year_stats(gdf, year)
