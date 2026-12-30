
# RoadVision AI — Satellite Road Network Extraction

## 1. Project structure
backend/
  main.py
  model.py
  train.py
  database.py
  requirements.txt
  dataset/images/
  dataset/masks/
  models/road_unet.keras

frontend/
  package.json
  index.html
  src/main.jsx
  src/style.css

## 2. Backend setup
Windows:
    cd backend
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn main:app --reload

API:
    http://127.0.0.1:8000
Swagger:
    http://127.0.0.1:8000/docs

## 3. Train the CNN/U-Net
Put paired images and masks in:
    backend/dataset/images
    backend/dataset/masks

Example:
    images/001.jpg
    masks/001.png

Run:
    cd backend
    python train.py

Then confirm:
    backend/models/road_unet.keras

Restart FastAPI after training.

## 4. Frontend
Open a second terminal:
    cd frontend
    npm install
    npm run dev

Open:
    http://localhost:5173

## 5. Important small-road design choices
This implementation uses:
- U-Net encoder/decoder CNN architecture
- Dice loss + road-weighted binary cross entropy
- lower inference threshold (0.35) to preserve faint/narrow roads
- 512x512 sliding-window inference with overlap
- no aggressive morphological opening
- nearest-neighbor mask resizing for training labels

These improve small-road retention, but no architecture can guarantee every road is detected. Final quality depends strongly on the dataset, image resolution, annotation quality, and training strategy.

## 6. Recommended dataset
For a major project, use a road-segmentation dataset such as SpaceNet or DeepGlobe, or your own labeled satellite images. Keep train/validation/test areas geographically separated to avoid leakage.

## 7. Production notes
For large images, tile inference is already implemented. For deployment, add authentication, file-size limits, rate limiting, object storage, and HTTPS.

## Advanced Road Network Features (integrated)

The updated backend adds these endpoints:

- `GET /api/results/{job_id}/network` — skeleton-derived graph nodes/edges, intersection and dead-end estimates, and connected road regions.
- `GET /api/results/{job_id}/density-grid?rows=5&columns=5` — regional pixel-based road-density grid and lowest-density cells.
- `POST /api/compare` — upload `earlier` and `later` images to compare predicted road masks; images must have the same dimensions and be spatially aligned.
- `POST /api/results/{job_id}/shortest-path` — JSON body `{"start_node": 0, "end_node": 1}` using node IDs from the network endpoint.
- `GET /api/results/{job_id}/geojson` — GeoJSON export. Supply `origin_lon`, `origin_lat`, `pixel_size_lon`, and `pixel_size_lat` query parameters from trusted georeferencing metadata.

The frontend now includes two-date comparison, network/density-grid analysis, and shortest-path node selection. The original extraction, history, image and CSV download features remain in place.

### Important measurement limits

Road density grid values are percentages of road-mask pixels per image cell. Graph coordinates and route lengths are image pixels, not metres or driving distance. GeoJSON export must only be used when the supplied pixel-to-geographic transform is accurate. Date comparison assumes images are co-registered (same area, scale, orientation and pixel alignment); otherwise apparent changes may be caused by image misalignment or different image conditions. Intersections and dead ends are estimates derived from the predicted mask skeleton and can be affected by segmentation errors.

### Install and run

Backend (from `backend`):

```bash
pip install -r requirements.txt
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Frontend (from `frontend`):

```bash
npm install
npm run dev
```

Place the trained Keras model at `backend/models/road_unet.keras` before starting extraction.
