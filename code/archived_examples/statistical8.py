"""
settlement_accessibility_with_poi_influence.py

- Requirements: geopandas, pandas, numpy, shapely, matplotlib, fiona
- Put this script in the same working folder where your building shapefiles and
  POI CSV are located (or edit the path constants below).
- Outputs are saved to 'report/statistical8/'.
"""

import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import box
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# -------------------------
# Config / file paths
# -------------------------
OUTPUT_DIR = "report/statistical8"
os.makedirs(OUTPUT_DIR, exist_ok=True)

POI_CSV = os.path.join("report", "statistical8", "poi_with_found_years.csv")

BUILDINGS = {
    "1961": "prediction/predicted_ortho1961.shp",
    "1978": "prediction/predicted_ortho1978.shp",
    "1990": "prediction/predicted_ortho1990.shp",
}

BUILDING_HEIGHT_FILES = {
    "1961": "DEM/building_heights_1961.shp",
    "1978": "DEM/building_heights_1978.shp",
    "1990": "DEM/building_heights_1990.shp",
}

ANALYSIS_YEARS = [1961, 1978, 1990]

# Grid cell size in meters (500 x 500m as requested)
CELL_SIZE = 200

# Walk/drive buffer radii for simple isochrone proxies (meters)
WALK_RADIUS_M = 1000
DRIVE_RADIUS_M = 5000

# Projected CRS for metric computations (UTM zone for Arizona)
# If your data uses a different CRS, change this to the correct EPSG.
CRS_PROJECTED = "EPSG:32612"   # UTM zone 12N - common for Arizona

# -------------------------
# Helper functions
# -------------------------
def ensure_crs(gdf, target_crs=CRS_PROJECTED):
    if gdf.crs is None:
        raise ValueError("Input GeoDataFrame has no CRS. Please set it before running.")
    return gdf.to_crs(target_crs)

def create_grid_from_buildings(building_gdfs, cell_size=CELL_SIZE):
    # union bounds of all building layers
    union_geom = gpd.GeoSeries([g.unary_union for g in building_gdfs]).unary_union
    minx, miny, maxx, maxy = union_geom.bounds
    pad = cell_size
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    xs = np.arange(minx, maxx, cell_size)
    ys = np.arange(miny, maxy, cell_size)
    polys = [box(x, y, x + cell_size, y + cell_size) for x in xs for y in ys]
    grid = gpd.GeoDataFrame({"geometry": polys}, crs=CRS_PROJECTED)
    # add a grid id
    grid = grid.reset_index().rename(columns={"index": "grid_idx"})
    return grid

def calc_density_score(buildings_gdf, grid_gdf):
    """
    Returns a pandas Series indexed by grid_idx with density score (sum floors / 0.25 km^2).
    Uses safe sjoin procedure that avoids index_right collisions.
    """
    # Prepare a grid copy with explicit 'grid_idx' column
    grid_reset = grid_gdf[["grid_idx", "geometry"]].copy()
    # spatial join: which building intersects which grid cell
    join = gpd.sjoin(buildings_gdf, grid_reset, how="inner", predicate="intersects", lsuffix="b", rsuffix="g")
    if join.empty:
        return pd.Series(dtype=float)
    # group by the grid_idx column (coming from grid_reset)
    floors_per_grid = join.groupby("grid_idx")["est_floors"].sum()
    density_score = floors_per_grid / 0.25  # per 0.25 km^2
    return density_score

def classify_settlement(row, t1="score_1961", t2="score_1978", t3="score_1990"):
    s1, s2, s3 = row[t1], row[t2], row[t3]
    # simple thresholds (tunable)
    HIGH = 20.0
    LOW = 2.0

    if s1 > HIGH and s2 > HIGH and s3 > HIGH:
        return "persistent_dense"
    if s1 < LOW and s2 < LOW and s3 < LOW:
        return "isolated"
    # monotonic increase
    if s1 < s2 and s2 < s3:
        return "horizontal_densification"
    # decline
    if s1 > s2 and s2 > s3:
        return "decline"
    # vertical densification: scores similar but floor totals increase (we can approximate with score increases smaller than big horizontal growth but with floor changes)
    if (s1 <= s2 <= s3) and ( (s2 - s1) < 5 and (s3 - s2) >= 5 ):
        return "vertical_densification"
    # redensification: dip then rise
    if s1 > s2 and s2 < s3:
        return "redensification"
    return "mixed"

# -------------------------
# 1) Load building footprints and merge floors/heights where possible
# -------------------------
print("Loading building layers and floors (if available)...")
buildings = {}
for year, path in BUILDINGS.items():
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing building shapefile: {path}")
    b = gpd.read_file(path)
    b = ensure_crs(b)
    # try to read height/floors file and transfer floors attribute via spatial join
    try:
        h_path = BUILDING_HEIGHT_FILES.get(year)
        if h_path and os.path.exists(h_path):
            h = gpd.read_file(h_path)
            h = ensure_crs(h)
            # find candidate columns for floors
            candidate_cols = [c for c in h.columns if c.lower() in ("est_floors","floor","stories","n_floors","num_floors","story")]
            if candidate_cols:
                floor_col = candidate_cols[0]
                # do a spatial join to get floors attribute (left: buildings, right: heights)
                tmp = gpd.sjoin(b, h[[floor_col, "geometry"]], how="left", predicate="intersects", rsuffix="h")
                # transfer floors into b
                tmp["est_floors"] = tmp[floor_col]
                # keep building columns and new floors
                keep_cols = [c for c in tmp.columns if c not in [floor_col]]
                b = tmp[keep_cols]
    except Exception as e:
        print(f"Warning merging heights for {year}: {e}")
    if "est_floors" not in b.columns:
        b["est_floors"] = 1.0
    b["est_floors"] = b["est_floors"].fillna(1.0).astype(float)
    buildings[year] = b

# -------------------------
# 2) Build grid and compute scores
# -------------------------
print("Creating grid and computing density scores...")
grid = create_grid_from_buildings(list(buildings.values()), cell_size=CELL_SIZE)

# compute density scores per year and attach to grid
for year, b in buildings.items():
    s = calc_density_score(b, grid)
    colname = f"score_{year}"
    grid[colname] = grid["grid_idx"].map(s.get).fillna(0.0)

# mark which grids have buildings in any year (only these will be considered for poi/accessibility)
grid["has_buildings"] = (grid["score_1961"] > 0) | (grid["score_1978"] > 0) | (grid["score_1990"] > 0)

# classify settlement dynamics
grid["settlement_type"] = grid.apply(classify_settlement, axis=1)

# Save grid with settlement classification for reference
grid_out_path = os.path.join(OUTPUT_DIR, "grid_settlement_dynamics.geojson")
grid.to_file(grid_out_path, driver="GeoJSON")
print("Saved grid with settlement dynamics to:", grid_out_path)

# -------------------------
# 3) Load POIs and convert to projected CRS
# -------------------------
print("Loading POIs CSV...")
if not os.path.exists(POI_CSV):
    raise FileNotFoundError(f"POI CSV not found at {POI_CSV}")

poi_df = pd.read_csv(POI_CSV)
required_cols = {"name","POI","year","lon","lat","category"}
if not required_cols.issubset(set(poi_df.columns)):
    raise ValueError(f"POI CSV is missing required columns; required: {required_cols}")

poi_gdf = gpd.GeoDataFrame(
    poi_df.copy(),
    geometry=gpd.points_from_xy(poi_df["lon"], poi_df["lat"]),
    crs="EPSG:4326"
)
poi_gdf = poi_gdf.to_crs(CRS_PROJECTED)
poi_gdf["year"] = poi_gdf["year"].astype(float)

# -------------------------
# 4) Accessibility analysis + per-year POI-category influence
# -------------------------
summary_rows = []
poi_influence_summary = []

for year in ANALYSIS_YEARS:
    print(f"\n--- ANALYSIS YEAR: {year} ---")
    pois_here = poi_gdf[poi_gdf["year"] <= year].copy()
    if pois_here.empty:
        print(f"No POIs opened <= {year}; skipping year.")
        continue

    # Filter to grids that have buildings
    grid_used = grid[grid["has_buildings"]].copy().reset_index(drop=True)

    # compute counts of POIs per grid by direct point-in-polygon (POIs inside grid cell)
    # use sjoin; to be safe with names, ensure grid_used has grid_idx column
    grid_for_join = grid_used[["grid_idx","geometry"]].copy()
    poi_in_grid = gpd.sjoin(pois_here, grid_for_join, how="left", predicate="within", rsuffix="g")
    # some POIs may fall outside grid (NaN grid_idx) - drop those
    poi_in_grid = poi_in_grid.dropna(subset=["grid_idx"])
    poi_in_grid["grid_idx"] = poi_in_grid["grid_idx"].astype(int)

    # For each grid compute number of POIs and number by category
    poi_counts = poi_in_grid.groupby("grid_idx").size().rename("poi_total_count")
    # count per category: returns multiindex (grid_idx, category)
    poi_cat_counts = poi_in_grid.groupby(["grid_idx","category"]).size().unstack(fill_value=0)

    # Attach counts to grid_used
    grid_used["poi_total_count"] = grid_used["grid_idx"].map(poi_counts.get).fillna(0).astype(int)
    # attach category counts for top categories (fill zeros for others)
    for cat in poi_gdf["category"].unique():
        col = f"poi_cat_{cat}"
        if cat in poi_cat_counts.columns:
            grid_used[col] = grid_used["grid_idx"].map(poi_cat_counts[cat].get).fillna(0).astype(int)
        else:
            grid_used[col] = 0

    # Simple accessibility: buffers around POIs (walk/drive) and how many POIs reachable per grid via buffer intersection
    pois_here["walk_buff"] = pois_here.geometry.buffer(WALK_RADIUS_M)
    pois_here["drive_buff"] = pois_here.geometry.buffer(DRIVE_RADIUS_M)

    walk_counts = []
    drive_counts = []
    for gcell in grid_used.geometry:
        walk_counts.append(int(pois_here["walk_buff"].intersects(gcell).sum()))
        drive_counts.append(int(pois_here["drive_buff"].intersects(gcell).sum()))

    grid_used["walk_poi_count"] = walk_counts
    grid_used["drive_poi_count"] = drive_counts

    # normalized indices (0-1)
    max_walk = grid_used["walk_poi_count"].max() or 1
    max_drive = grid_used["drive_poi_count"].max() or 1
    grid_used["walk_access_idx"] = grid_used["walk_poi_count"] / max_walk
    grid_used["drive_access_idx"] = grid_used["drive_poi_count"] / max_drive

    # Save per-year grid accessibility (geojson + csv)
    geojson_out = os.path.join(OUTPUT_DIR, f"grid_accessibility_{year}.geojson")
    csv_out = os.path.join(OUTPUT_DIR, f"grid_accessibility_{year}.csv")
    grid_used.to_file(geojson_out, driver="GeoJSON")
    grid_used.drop(columns="geometry").to_csv(csv_out, index=False)
    print("Saved grid accessibility:", geojson_out, csv_out)

    # Save the three plots per year: walk, drive, combined bins
    # Plot rules: use matplotlib, one figure per plot
    # Plot A: Walk accessibility (continuous colormap)
    fig, ax = plt.subplots(figsize=(12,10))
    grid_used.plot(column="walk_access_idx", ax=ax, legend=True)
    # overlay POIs and buffers
    pois_here["walk_buff"].plot(ax=ax, facecolor="none", edgecolor="green", linewidth=0.6, alpha=0.6)
    pois_here["drive_buff"].plot(ax=ax, facecolor="none", edgecolor="blue", linewidth=0.6, alpha=0.4)
    pois_here.plot(ax=ax, color="black", markersize=6)
    plt.title(f"Walk accessibility to POIs (opened ≤ {year})")
    plt.axis("off")
    out_walk_png = os.path.join(OUTPUT_DIR, f"accessibility_walk_{year}.png")
    plt.savefig(out_walk_png, dpi=300, bbox_inches="tight")
    plt.close()

    # Plot B: Drive accessibility
    fig, ax = plt.subplots(figsize=(12,10))
    grid_used.plot(column="drive_access_idx", ax=ax, legend=True)
    pois_here["walk_buff"].plot(ax=ax, facecolor="none", edgecolor="green", linewidth=0.6, alpha=0.4)
    pois_here["drive_buff"].plot(ax=ax, facecolor="none", edgecolor="blue", linewidth=0.6, alpha=0.6)
    pois_here.plot(ax=ax, color="black", markersize=6)
    plt.title(f"Drive accessibility to POIs (opened ≤ {year})")
    plt.axis("off")
    out_drive_png = os.path.join(OUTPUT_DIR, f"accessibility_drive_{year}.png")
    plt.savefig(out_drive_png, dpi=300, bbox_inches="tight")
    plt.close()

    # Plot C: Combined bins (walk: low/med/high, drive: low/med/high) as categorical combos
    bins = [0, 0.33, 0.66, 1.0]
    labels = ["low", "medium", "high"]
    grid_used["walk_bin"] = pd.cut(grid_used["walk_access_idx"], bins=bins, labels=labels, include_lowest=True)
    grid_used["drive_bin"] = pd.cut(grid_used["drive_access_idx"], bins=bins, labels=labels, include_lowest=True)
    grid_used["access_combo"] = grid_used.apply(lambda r: f"W:{r['walk_bin']}_D:{r['drive_bin']}", axis=1)

    unique_combos = list(grid_used["access_combo"].unique())
    cmap = plt.cm.get_cmap("tab20", max(len(unique_combos),1))
    combo_color = {c: cmap(i) for i,c in enumerate(unique_combos)}

    fig, ax = plt.subplots(figsize=(12,10))
    grid_used.plot(color=grid_used["access_combo"].map(combo_color), ax=ax, edgecolor="none")
    pois_here.plot(ax=ax, color="black", markersize=5)
    pois_here["walk_buff"].plot(ax=ax, facecolor="none", edgecolor="green", linewidth=0.6, alpha=0.6)
    pois_here["drive_buff"].plot(ax=ax, facecolor="none", edgecolor="blue", linewidth=0.6, alpha=0.6)
    plt.title(f"Combined walk/drive accessibility bins (opened ≤ {year})")
    plt.axis("off")
    # legend for combos
    handles = [mpatches.Patch(color=combo_color[c], label=str(c)) for c in unique_combos]
    ax.legend(handles=handles, loc="upper right", fontsize=8, title="W:walk / D:drive")
    out_combined_png = os.path.join(OUTPUT_DIR, f"accessibility_combined_{year}.png")
    plt.savefig(out_combined_png, dpi=300, bbox_inches="tight")
    plt.close()

    # Summaries for this year
    summary_rows.append({
        "year": year,
        "num_grids_evaluated": len(grid_used),
        "num_POIs_available": len(pois_here),
        "mean_walk_access_idx": float(grid_used["walk_access_idx"].mean()),
        "mean_drive_access_idx": float(grid_used["drive_access_idx"].mean()),
        "walk_png": out_walk_png,
        "drive_png": out_drive_png,
        "combined_png": out_combined_png,
        "grid_csv": csv_out
    })

    # -------------------------
    # POI category influence analysis:
    # For each POI category compute:
    #   - number of grids that contain at least one POI of that category
    #   - distribution of settlement types among those grids
    #   - average score change between first and last year for those grids
    # -------------------------
    poi_cat_list = sorted(poi_gdf["category"].unique())
    cat_rows = []

    # compute score differences per grid in case we want magnitude of change
    grid_used["score_change_61_90"] = grid_used["score_1990"] - grid_used["score_1961"]
    for cat in poi_cat_list:
        col_name = f"poi_cat_{cat}"
        if col_name not in grid_used.columns:
            # no POIs of this category fall inside any grid
            num_grids_with_cat = 0
            cat_rows.append({
                "year": year,
                "category": cat,
                "num_grids_with_cat": 0,
                "pct_grids_with_cat": 0.0,
                "mean_score_change_61_90": 0.0,
                "dominant_settlement_type": None
            })
            continue

        subset = grid_used[grid_used[col_name] > 0]
        num_grids_with_cat = len(subset)
        pct_grids_with_cat = num_grids_with_cat / max(1, len(grid_used))
        mean_score_change = float(subset["score_change_61_90"].mean()) if num_grids_with_cat > 0 else 0.0
        # determine dominant settlement type among grids that contain this category
        if num_grids_with_cat > 0:
            dominant_type = subset["settlement_type"].value_counts().idxmax()
        else:
            dominant_type = None
        cat_rows.append({
            "year": year,
            "category": cat,
            "num_grids_with_cat": int(num_grids_with_cat),
            "pct_grids_with_cat": float(pct_grids_with_cat),
            "mean_score_change_61_90": float(mean_score_change),
            "dominant_settlement_type": dominant_type
        })

    poi_influence_summary.extend(cat_rows)

# -------------------------
# 5) Save summaries and auto-generate interpretation text
# -------------------------
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(OUTPUT_DIR, "accessibility_summary.csv"), index=False)

poi_infl_df = pd.DataFrame(poi_influence_summary)
poi_infl_df.to_csv(os.path.join(OUTPUT_DIR, "poi_category_influence_by_year.csv"), index=False)

# Auto-generate interpretation (draft)
interpret_lines = []
interpret_lines.append("Accessibility & POI influence interpretation (automated draft)\n")
interpret_lines.append("This document links POIs (by category) to settlement dynamics observed in the 1961-1990 timeline in Casa Grande.\n")
interpret_lines.append("Summary of accessibility (per year):\n")

for idx, row in summary_df.iterrows():
    interpret_lines.append(f"Year {int(row['year'])}:")
    interpret_lines.append(f"  - POIs available (opened ≤ year): {int(row['num_POIs_available'])}")
    interpret_lines.append(f"  - Grids evaluated (only grids with buildings): {int(row['num_grids_evaluated'])}")
    interpret_lines.append(f"  - Mean walk accessibility index (0-1): {row['mean_walk_access_idx']:.3f}")
    interpret_lines.append(f"  - Mean drive accessibility index (0-1): {row['mean_drive_access_idx']:.3f}")
    interpret_lines.append("")

interpret_lines.append("\nPOI category influence (top observations by year):\n")

# For each year, pick top categories by number of grids and by mean_score_change
for year in ANALYSIS_YEARS:
    interpret_lines.append(f"--- Year {year} ---")
    df_year = poi_infl_df[poi_infl_df["year"] == year].copy()
    if df_year.empty:
        interpret_lines.append("  No POI-category data for this year.\n")
        continue
    # top 3 categories by number of grids
    top_by_grids = df_year.sort_values("num_grids_with_cat", ascending=False).head(5)
    interpret_lines.append("  Top categories by spatial presence (grids containing POIs of this category):")
    for _, r in top_by_grids.head(3).iterrows():
        interpret_lines.append(f"    - {r['category']}: present in {int(r['num_grids_with_cat'])} grids ({r['pct_grids_with_cat']*100:.1f}% of evaluated grids). Dominant settlement type there: {r['dominant_settlement_type']}.")
    # top categories by mean score change
    top_by_change = df_year.sort_values("mean_score_change_61_90", ascending=False).head(5)
    interpret_lines.append("  Categories associated with the largest mean vertical/horizontal score changes (1961→1990):")
    for _, r in top_by_change.head(3).iterrows():
        interpret_lines.append(f"    - {r['category']}: mean score change = {r['mean_score_change_61_90']:.2f} (dominant settlement type: {r['dominant_settlement_type']})")
    # automated observations heuristics
    interpret_lines.append("  Observations (automated heuristics):")
    # if retail / service categories often top by grids -> suggest commercial influence on spread
    if any(s in top_by_grids["category"].values for s in ["retail","service","shopping center","fast_food","retail/pharmacy","bank","factory"]):
        interpret_lines.append("    * Commercial / service POIs appear in many grids — this suggests commercial growth likely supported nearby building expansion or mixed-use development.")
    if any(s in top_by_grids["category"].values for s in ["school","educational","kindergarten"]):
        interpret_lines.append("    * Educational institutions feature among top categories — schools often anchor residential growth (family housing) and sometimes lead to increased density nearby.")
    if any(s in top_by_grids["category"].values for s in ["hotel","entertainment","theater","park"]):
        interpret_lines.append("    * Entertainment/hospitality POIs cluster in certain areas — these can attract services and spur local densification or redevelopment.")
    # if mean_walk_access_idx low -> car oriented
    mean_walk = summary_df[summary_df["year"]==year]["mean_walk_access_idx"].values
    if len(mean_walk) and mean_walk[0] < 0.4:
        interpret_lines.append("    * Overall walk accessibility is low in this year -> suggests car-orientation and likely car-driven patterns of development.")
    interpret_lines.append("")

# Save interpretation
interpret_path = os.path.join(OUTPUT_DIR, "poi_influence_interpretation.txt")
with open(interpret_path, "w", encoding="utf-8") as f:
    f.write("\n".join(interpret_lines))

print("\nSaved POI influence interpretation to:", interpret_path)
print("Saved poi-category summary CSV to:", os.path.join(OUTPUT_DIR, "poi_category_influence_by_year.csv"))
print("Saved accessibility summary to:", os.path.join(OUTPUT_DIR, "accessibility_summary.csv"))
print("All outputs in folder:", OUTPUT_DIR)



# Load accessibility summary
summary_path = os.path.join(OUTPUT_DIR, "accessibility_summary.csv")
summary_df = pd.read_csv(summary_path)

# Values to plot
years = summary_df["year"].astype(str).tolist()
pois = summary_df["num_POIs_available"].tolist()
walk = summary_df["mean_walk_access_idx"].tolist()
drive = summary_df["mean_drive_access_idx"].tolist()

# Normalize walk & drive to make them comparable with counts (optional scaling)
# You can remove this if you want the raw 0–1 values
walk_scaled = [w * 100 for w in walk]   # scale up to make visible
drive_scaled = [d * 100 for d in drive]

# Grouped bar chart
x = np.arange(len(years))  # the label locations
width = 0.2  # width of each bar

fig, ax = plt.subplots(figsize=(10,6))
ax.bar(x - 0.5*width, pois, width, label="POIs")
ax.bar(x + 0.5*width, walk_scaled, width, label="Walk Index (x100)")
ax.bar(x + 1.5*width, drive_scaled, width, label="Drive Index (x100)")

# Labels & style
ax.set_title("Summary of Accessibility and Settlement Indicators", fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(years)
ax.set_ylabel("Values (indices scaled x100)", fontsize=12)
ax.legend()
ax.grid(True, linestyle="--", alpha=0.5, axis="y")

# Save
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "accessibility_summary_grouped.png"), dpi=300, bbox_inches="tight")
plt.show()



poi_infl_path = os.path.join(OUTPUT_DIR, "poi_category_influence_by_year.csv")
poi_df = pd.read_csv(poi_infl_path)

# Create circular plots per year
for year in sorted(poi_df["year"].unique()):
    df_year = poi_df[poi_df["year"] == year].copy()
    if df_year.empty:
        continue
    
    # Use number of grids with category as "influence weight"
    sizes = df_year["num_grids_with_cat"]  # <--- corrected column
    labels = df_year["category"]

    # Optional: only keep top categories, group rest into "Other"
    topN = 6
    if len(sizes) > topN:
        top_df = df_year.nlargest(topN, "num_grids_with_cat")
        other_val = sizes.sum() - top_df["num_grids_with_cat"].sum()
        sizes = list(top_df["num_grids_with_cat"]) + [other_val]
        labels = list(top_df["category"]) + ["Other"]

    # Plot
    fig, ax = plt.subplots(figsize=(7,7))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        startangle=140,
        textprops={"fontsize": 10}
    )
    ax.set_title(f"POI Category Influence – {year}", fontsize=14)

    # Save
    plt.savefig(os.path.join(OUTPUT_DIR, f"poi_influence_pie_{year}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)



