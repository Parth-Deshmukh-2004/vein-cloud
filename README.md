# vein-cloud — Cloud Server for NIR Vein Visualization

Flask cloud server for the AI near-infrared (NIR) vein visualization project. A Raspberry Pi captures infrared frames and sends them here; this server enhances each frame with OpenCV and serves a live web UI plus a projection view.

## What it does

- Receives NIR frames from the Pi over HTTP
- Enhances frames with OpenCV: CLAHE contrast, gamma, bilateral denoise, sharpen, morphology
- Serves a browser UI with a live feed, FPS counter, and projection controls (brightness, contrast, invert, flip, rotate, crosshair, grid)
- Lets the viewer tune processing settings live from the browser

## Tech stack

- Python, Flask, OpenCV (`cv2`), NumPy
- Deployed with a `Procfile` (Heroku-style process file)

## Run locally

```bash
pip install -r requirements.txt.txt
python cloud_server.py
```

Then open `http://127.0.0.1:5000`. The port can be changed with the `PORT` environment variable.

## Related repos

- [vein-visualizer](https://github.com/Parth-Deshmukh-2004/vein-visualizer) — the full edge-to-cloud vein visualization system
- [vein-viewer](https://github.com/Parth-Deshmukh-2004/vein-viewer) — the image-processing API this server works with
