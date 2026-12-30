from satellite_validator import validate_satellite_image
from skimage.morphology import skeletonize
from pathlib import Path
from uuid import uuid4
import shutil
import csv
import io

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from database import init_db, save_result, list_results
from model import RoadUNet, predict_with_tiling

BASE = Path(__file__).resolve().parent
UPLOADS = BASE / "uploads"
OUTPUTS = BASE / "outputs"
MODEL_PATH = BASE / "models" / "road_unet.keras"

UPLOADS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)
(MODEL_PATH.parent).mkdir(exist_ok=True)

app = FastAPI(title="Satellite Road Extraction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()

try:
    model = RoadUNet.load(MODEL_PATH)

    def predict_mask(rgb):
        input_h = model.input_shape[1]
        input_w = model.input_shape[2]

        resized = cv2.resize(rgb, (input_w, input_h))
        image_array = resized.astype(np.float32) / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        prediction = model.predict(image_array, verbose=0)[0, :, :, 0]

        mask = (prediction >= 0.35).astype(np.uint8) * 255

        mask = cv2.resize(
            mask,
            (rgb.shape[1], rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        return mask

    model.predict_mask = predict_mask
    print("MODEL LOADED SUCCESSFULLY")

except Exception as e:
    model = None
    print("MODEL LOADING ERROR:", repr(e))

def require_satellite(rgb):
    is_valid, message = validate_satellite_image(rgb)
    if not is_valid:
        raise HTTPException(status_code=400, detail=message or "Invalid image! Please upload a satellite image.")


def read_upload_image(file):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")
    try:
        file.file.seek(0)
        with Image.open(file.file) as image:
            return np.array(image.convert("RGB"))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image.")


def analyze_mask(mask):
    """Image-based metrics. Values are in pixels, not real-world units."""
    binary = (mask > 127).astype(np.uint8)
    total = int(binary.size)
    road_pixels = int(binary.sum())
    density = (road_pixels / total * 100.0) if total else 0.0

    # Estimate road width from the distance transform of the segmented road area.
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    skeleton = cv2.ximgproc.thinning(binary * 255) if hasattr(cv2, "ximgproc") else None
    if skeleton is None:
        from skimage.morphology import skeletonize
        skeleton = skeletonize(binary > 0).astype(np.uint8) * 255
    skel_pixels = skeleton > 0
    widths = (dist[skel_pixels] * 2.0) if np.any(skel_pixels) else np.array([])
    avg_width = float(np.mean(widths)) if widths.size else 0.0

    # Count connected road regions in the segmented mask.
    component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
    components = max(0, component_count - 1)
    # Approximate junction pixels where skeleton has 3 or more neighbours.
    sk = (skeleton > 0).astype(np.uint8)
    neighbours = cv2.filter2D(sk, -1, np.ones((3, 3), np.uint8)) - sk
    junction_pixels = (sk > 0) & (neighbours >= 3)
    junction_count = int(cv2.connectedComponents(junction_pixels.astype(np.uint8), 8)[0] - 1)

    # Transparent heuristic classes based on image-space width only.
    narrow = int(np.sum(widths < 4))
    medium = int(np.sum((widths >= 4) & (widths < 8)))
    wide = int(np.sum(widths >= 8))
    return {
        "road_density_percent": round(density, 2),
        "average_road_width_pixels": round(avg_width, 2),
        "intersection_estimate": junction_count,
        "connected_road_regions": components,
        "road_skeleton_pixels": int(skel_pixels.sum()),
        "width_class_pixels": {"narrow": narrow, "medium": medium, "wide": wide},
        "measurement_note": "Image-pixel estimates only. Real-world width, length and area require image scale/georeferencing.",
        "classification_note": "Width classes are heuristic pixel ranges, not official road categories."
    }
@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/api/extract")
async def extract_road(file: UploadFile = File(...)):
    global model

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload a valid image file.")

    job_id = str(uuid4())
    original_name = Path(file.filename or "satellite.png").name
    input_path = UPLOADS / f"{job_id}_{original_name}"
    output_path = OUTPUTS / f"{job_id}_road_mask.png"

    if model is None:
        raise HTTPException(
            503,
            "AI model is not loaded. Train the model first and place road_unet.keras in backend/models/."
        )

    try:
        rgb = read_upload_image(file)
        require_satellite(rgb)
        file.file.seek(0)
        with input_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Predict roads using tiled prediction
        probability = predict_with_tiling(
            model,
            rgb,
            tile=256,
            overlap=128
        )

        # Convert prediction into a binary mask
        mask = (probability >= 0.20).astype(np.uint8) * 255

        # Connect small gaps in detected roads
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=2
        )


        analysis = analyze_mask(mask)
        Image.fromarray(mask).save(output_path)

        save_result(
            job_id=job_id,
            original_name=original_name,
            input_path=str(input_path),
            output_path=str(output_path),
        )

        return {
            "id": job_id,
            "filename": original_name,
            "mask_url": f"/api/results/{job_id}/mask",
            "original_url": f"/api/results/{job_id}/original",
            "analysis": analysis,
        }
    except HTTPException:
        input_path.unlink(missing_ok=True)
        raise

    except Exception as exc:
        input_path.unlink(missing_ok=True)
        raise HTTPException(
            500,
            f"Image processing failed: {exc}"
        )

@app.get("/api/results/{job_id}/report.csv")
def download_report(job_id: str):
    row = next((r for r in list_results() if r["id"] == job_id), None)
    if not row:
        raise HTTPException(404, "Result not found.")
    path = Path(row["output_path"])
    if not path.exists():
        raise HTTPException(404, "Mask file not found.")
    mask = np.array(Image.open(path).convert("L"))
    metrics = analyze_mask(mask)
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["Metric", "Value"])
    for key, value in metrics.items():
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                writer.writerow([f"{key}_{subkey}", subvalue])
        else:
            writer.writerow([key, value])
    stream.seek(0)
    return StreamingResponse(iter([stream.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="roadvision_report_{job_id}.csv"'})

@app.get("/api/results")
def history():
    return {"results": list_results()}

@app.get("/api/results/{job_id}/mask")
def get_mask(job_id: str):
    row = next((r for r in list_results() if r["id"] == job_id), None)
    if not row:
        raise HTTPException(404, "Result not found.")
    path = Path(row["output_path"])
    if not path.exists():
        raise HTTPException(404, "Mask file not found.")
    return FileResponse(path, media_type="image/png", filename=f"{job_id}_road_mask.png")

@app.get("/api/results/{job_id}/original")
def get_original(job_id: str):
    row = next((r for r in list_results() if r["id"] == job_id), None)
    if not row:
        raise HTTPException(404, "Result not found.")
    path = Path(row["input_path"])
    if not path.exists():
        raise HTTPException(404, "Original file not found.")
    return FileResponse(path, filename=row["original_name"])

@app.get("/api/results/{job_id}/download")
def download_mask(job_id: str):
    row = next((r for r in list_results() if r["id"] == job_id), None)
    if not row:
        raise HTTPException(404, "Result not found.")
    path = Path(row["output_path"])
    if not path.exists():
        raise HTTPException(404, "Mask file not found.")
    return FileResponse(
        path,
        media_type="image/png",
        filename=f"road_extraction_{job_id}.png",
        headers={"Content-Disposition": f'attachment; filename="road_extraction_{job_id}.png"'}
    )

# --- Advanced road-network analysis endpoints ---
from network_analysis import build_pixel_graph, density_grid
from fastapi import Body


def _result_mask_path(job_id: str):
    row = next((r for r in list_results() if r["id"] == job_id), None)
    if not row:
        raise HTTPException(404, "Result not found.")
    path = Path(row["output_path"])
    if not path.exists():
        raise HTTPException(404, "Stored road mask not found.")
    return path


@app.get("/api/results/{job_id}/network")
def road_network(job_id: str):
    mask = np.array(Image.open(_result_mask_path(job_id)).convert("L"))
    return build_pixel_graph(mask)


@app.get("/api/results/{job_id}/density-grid")
def road_density_grid(job_id: str, rows: int = 5, columns: int = 5):
    if not (2 <= rows <= 20 and 2 <= columns <= 20):
        raise HTTPException(400, "Rows and columns must be between 2 and 20.")
    mask = np.array(Image.open(_result_mask_path(job_id)).convert("L"))
    return density_grid(mask, rows, columns)


@app.post("/api/compare")
async def compare_roads(earlier: UploadFile = File(...), later: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "AI model is not loaded.")
    try:
        a = read_upload_image(earlier)
        b = read_upload_image(later)
        require_satellite(a)
        require_satellite(b)
        if a.shape[:2] != b.shape[:2]:
            b = cv2.resize(
                b,
                (a.shape[1], a.shape[0]),
                interpolation=cv2.INTER_LINEAR
            )

        ma = (predict_mask(a) > 127)
        mb = (predict_mask(b) > 127)
        if ma.shape != mb.shape:
            raise HTTPException(400, "Predicted masks have different dimensions.")
        # Require a small local neighborhood agreement to reduce isolated pixel noise.
        kernel = np.ones((3, 3), np.uint8)
        old = cv2.morphologyEx(ma.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
        new = cv2.morphologyEx(mb.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
        added, removed, unchanged = new & ~old, old & ~new, old & new
        overlay = np.zeros((*old.shape, 3), dtype=np.uint8)
        overlay[added] = (0, 200, 0)       # green: new
        overlay[removed] = (220, 30, 30)   # red: removed
        overlay[unchanged] = (35, 90, 230) # blue: unchanged
        ok, enc = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        if not ok:
            raise HTTPException(500, "Could not encode comparison image.")
        total = old.size or 1
        return {"change_percent": round(float((added.sum()+removed.sum())/total*100), 2),
                "new_road_pixels": int(added.sum()), "removed_road_pixels": int(removed.sum()),
                "unchanged_road_pixels": int(unchanged.sum()),
                "image": __import__("base64").b64encode(enc.tobytes()).decode("ascii"),
                "legend": {"green": "Newly detected road pixels", "red": "Road pixels no longer detected", "blue": "Unchanged road pixels"},
                "warning": "This is a pixel-level comparison. Images must be co-registered and captured at comparable resolution; differences can also come from lighting, season, image quality or model errors."}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"Could not compare images: {exc}")


@app.post("/api/results/{job_id}/shortest-path")
def shortest_road_path(job_id: str, payload: dict = Body(...)):
    """Find shortest route between graph node IDs returned by /network."""
    try:
        import networkx as nx
    except ImportError:
        raise HTTPException(503, "Install networkx to use shortest paths.")
    graph_data = road_network(job_id)
    start, end = payload.get("start_node"), payload.get("end_node")
    node_ids = {n["id"] for n in graph_data["nodes"]}
    if start not in node_ids or end not in node_ids:
        raise HTTPException(400, "Choose valid start_node and end_node IDs from the road network graph.")
    g = nx.Graph()
    for node in graph_data["nodes"]: g.add_node(node["id"], x=node["x"], y=node["y"])
    for edge in graph_data["edges"]: g.add_edge(edge["source"], edge["target"], weight=edge["length_pixels"], coordinates=edge["coordinates"])
    try:
        route = nx.shortest_path(g, source=start, target=end, weight="weight")
        length = nx.shortest_path_length(g, source=start, target=end, weight="weight")
    except nx.NetworkXNoPath:
        raise HTTPException(404, "No connected road route exists between these nodes.")
    route_edges = []
    for u, v in zip(route, route[1:]):
        data = g.get_edge_data(u, v)
        coords = data["coordinates"]
        if coords and coords[0] == [graph_data["nodes"][v]["x"], graph_data["nodes"][v]["y"]]: coords = list(reversed(coords))
        route_edges.extend(coords if not route_edges else coords[1:])
    return {"node_path": route, "length_pixels": round(float(length), 2), "path_coordinates": route_edges,
            "note": "Shortest path is measured in image pixels. It is not a driving-time or geographic route."}


@app.get("/api/results/{job_id}/geojson")
def export_geojson(job_id: str, origin_lon: float | None = None, origin_lat: float | None = None,
                   pixel_size_lon: float | None = None, pixel_size_lat: float | None = None):
    """Export graph as GeoJSON only when a valid pixel-to-geographic transform is supplied."""
    if None in (origin_lon, origin_lat, pixel_size_lon, pixel_size_lat):
        raise HTTPException(400, "GeoJSON export needs georeferencing: origin_lon, origin_lat, pixel_size_lon and pixel_size_lat.")
    if pixel_size_lon == 0 or pixel_size_lat == 0:
        raise HTTPException(400, "Pixel geographic scale values cannot be zero.")
    data = road_network(job_id)
    features = []
    def geo(x, y): return [origin_lon + x * pixel_size_lon, origin_lat - y * pixel_size_lat]
    for edge in data["edges"]:
        features.append({"type":"Feature", "properties":{"kind":"road_segment", "edge_id":edge["id"], "source":edge["source"], "target":edge["target"], "length_pixels":edge["length_pixels"]},
                         "geometry":{"type":"LineString", "coordinates":[geo(x,y) for x,y in edge["coordinates"]]}})
    for node in data["nodes"]:
        features.append({"type":"Feature", "properties":{"kind":node["type"], "node_id":node["id"]},
                         "geometry":{"type":"Point", "coordinates":geo(node["x"],node["y"])}})
    return {"type":"FeatureCollection", "features":features,
            "properties":{"coordinate_reference":"WGS84 longitude/latitude; derived from user-supplied pixel transform", "warning":"Verify supplied georeferencing values before using this file in GIS."}}
@app.post("/api/validate")
async def validate_image(file: UploadFile = File(...)):
    rgb = read_upload_image(file)
    require_satellite(rgb)
    return {"valid": True, "message": "Valid satellite image"}
