import os
import numpy as np
import rasterio
import tensorflow as tf
import geopandas as gpd
from rasterio.transform import from_origin
import cv2
from shapely.geometry import Polygon
from tensorflow.keras.models import load_model
from skimage.morphology import remove_small_objects, remove_small_holes, binary_opening, binary_closing, disk

# Parameters
patch_size = 256
overlap = 128
prediction_threshold = 0.5

# Load model (trained with grayscale input & 3 outputs)
model = load_model(
    "trained_models/final_model.keras",  # <-- update with your path
    compile=False
)

def load_large_image_gray(image_path):
    """Load and normalize a grayscale orthoimage."""
    with rasterio.open(image_path) as src:
        image = src.read(1).astype(np.float32)
        transform = src.transform
        crs = src.crs
        min_val, max_val = np.nanmin(image), np.nanmax(image)
        image = (image - min_val) / (max_val - min_val) if max_val > min_val else np.zeros_like(image)
        image = np.expand_dims(image, axis=-1)  # (H,W,1)
    return image, transform, crs

def patchify_large_image(image, patch_size=patch_size, overlap=overlap):
    """Split large orthoimage into overlapping patches."""
    h, w, _ = image.shape
    stride = patch_size - overlap
    patches, positions = [], []
    for i in range(0, h - patch_size + 1, stride):
        for j in range(0, w - patch_size + 1, stride):
            patch = image[i:i+patch_size, j:j+patch_size, :]
            patches.append(patch)
            positions.append((i, j))
    return np.array(patches), positions, (h, w)

def reconstruct_from_patches(patches, positions, image_shape, patch_size=patch_size, overlap=overlap):
    """Rebuild the full-size mask from overlapping patch predictions."""
    h, w = image_shape
    stride = patch_size - overlap
    output_mask = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.int32)
    for patch, (i, j) in zip(patches, positions):
        patch = patch.squeeze()
        output_mask[i:i+patch_size, j:j+patch_size] += patch
        count[i:i+patch_size, j:j+patch_size] += 1
    count[count == 0] = 1
    return output_mask / count

def postprocess_mask(mask, min_size=100, struct_elem_radius=2):
    """Morphological cleaning: remove noise, close gaps."""
    binary = mask > prediction_threshold
    binary = remove_small_objects(binary, min_size=min_size)
    binary = remove_small_holes(binary, area_threshold=min_size)
    binary = binary_opening(binary, footprint=disk(struct_elem_radius))
    binary = binary_closing(binary, footprint=disk(struct_elem_radius))
    return binary.astype(np.uint8)

def mask_to_shapefile(mask, transform, crs, output_shp, simplify_tolerance=1.0):
    """Convert binary mask to polygons and save as shapefile."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if len(contour) >= 3:
            approx = cv2.approxPolyDP(contour, epsilon=simplify_tolerance, closed=True)
            if len(approx) >= 4:
                poly_coords = [transform * (pt[0][0], pt[0][1]) for pt in approx]
                poly = Polygon(poly_coords)
                if poly.is_valid and not poly.is_empty:
                    polygons.append(poly)
    if polygons:
        gdf = gpd.GeoDataFrame(geometry=polygons, crs=crs)
        gdf.to_file(output_shp)
        print(f"✅ Shapefile saved: {output_shp}")
    else:
        print("⚠️ No valid polygons found in prediction.")

def predict_buildings(image_path, output_shapefile):
    print(f"📂 Loading image: {image_path}")
    image, transform, crs = load_large_image_gray(image_path)
    patches, positions, image_shape = patchify_large_image(image)

    print(f"🤖 Predicting on {len(patches)} patches...")
    preds = model.predict(patches, batch_size=8)

    # preds = [mask_out, edge_out, dt_out]
    mask_patches = preds[0].squeeze(axis=-1)

    # Stitch back full mask
    mask = reconstruct_from_patches(mask_patches, positions, image_shape)

    print("🧼 Applying morphological postprocessing...")
    clean_mask = postprocess_mask(mask)

    print("🗺️ Converting mask to shapefile...")
    mask_to_shapefile(clean_mask, transform, crs, output_shapefile)

# Example run
predict_buildings(
    "ortho/part1978.tif",
    "prediction/part1978_final.shp"
)
