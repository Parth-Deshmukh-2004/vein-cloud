import os
from flask import Flask, Response, request, jsonify, render_template_string
import cv2
import numpy as np
import time

app = Flask(__name__)

settings = {
    'mode': 0,
    'clahe_clip': 6.0,
    'bilateral_d': 15,
    'bilateral_sigma': 100,
    'sharpen': 2.5,
    'gamma': 1.5,
    'morphology': 5,
    'proj_brightness': 1.0,
    'proj_contrast': 1.0,
    'proj_invert': False,
    'proj_zoom': 100,
    'proj_flip_h': False,
    'proj_flip_v': False,
    'proj_rotate': 0,
    'show_crosshair': False,
    'show_grid': False,
    'proj_color': 'green',
}

latest_processed = None
_gamma_cache = {}


def adjust_gamma(image, gamma=1.0):
    if gamma not in _gamma_cache:
        invGamma = 1.0 / gamma
        _gamma_cache[gamma] = np.array(
            [((i / 255.0) ** invGamma) * 255 for i in range(256)]
        ).astype("uint8")
    return cv2.LUT(image, _gamma_cache[gamma])


def process_frame(frame):
    mode = settings['mode']
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    gray = adjust_gamma(gray, settings['gamma'])
    denoised = cv2.bilateralFilter(gray, settings['bilateral_d'],
                                   settings['bilateral_sigma'],
                                   settings['bilateral_sigma'])
    clahe = cv2.createCLAHE(clipLimit=settings['clahe_clip'], tileGridSize=(4, 4))
    enhanced = clahe.apply(denoised)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (settings['morphology'], settings['morphology']))
    blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel)
    enhanced = cv2.add(enhanced, blackhat)
    inverted = cv2.bitwise_not(enhanced)

    if settings['sharpen'] > 1.0:
        ks = np.array([[-2,-2,-2],[-2,17,-2],[-2,-2,-2]]) * (settings['sharpen'] / 2.0)
        sharpened = np.clip(cv2.filter2D(inverted, -1, ks), 0, 255).astype(np.uint8)
    else:
        sharpened = inverted

    if mode == 0:
        _, b = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, kc)
        b = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))
        base = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
    elif mode == 1:
        base = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    elif mode == 2:
        base = cv2.applyColorMap(sharpened, cv2.COLORMAP_OCEAN)
    elif mode == 3:
        _, b = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        base = np.zeros((*b.shape, 3), dtype=np.uint8)
        base[b > 0] = [0, 255, 0]
    elif mode == 4:
        edges = cv2.dilate(cv2.Canny(sharpened, 30, 90), np.ones((2,2), np.uint8))
        base = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
        base[edges > 0] = [0, 255, 255]
    else:
        _, b = cv2.threshold(sharpened, 150, 255, cv2.THRESH_BINARY)
        edges = cv2.dilate(cv2.Canny(enhanced, 40, 120), np.ones((3,3), np.uint8))
        base = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
        base[edges > 0] = [255, 0, 255]

    return apply_projection(base)


def apply_projection(frame):
    result = np.clip(
        frame.astype(np.float32) * settings['proj_contrast'] * settings['proj_brightness'],
        0, 255
    ).astype(np.uint8)

    if settings['proj_invert']:
        result = cv2.bitwise_not(result)

    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    colored = np.zeros_like(result)
    c = settings['proj_color']
    if c == 'green':
        colored[:,:,1] = gray
    elif c == 'cyan':
        colored[:,:,0] = gray; colored[:,:,1] = gray
    elif c == 'amber':
        colored[:,:,2] = gray; colored[:,:,1] = (gray * 0.7).astype(np.uint8)
    elif c == 'red':
        colored[:,:,2] = gray
    else:
        colored = result
    result = colored

    if settings['proj_zoom'] != 100:
        h, w = result.shape[:2]
        scale = settings['proj_zoom'] / 100.0
        nh, nw = int(h * scale), int(w * scale)
        if scale < 1.0:
            canvas = np.zeros_like(result)
            yo, xo = (h-nh)//2, (w-nw)//2
            canvas[yo:yo+nh, xo:xo+nw] = cv2.resize(result, (nw, nh))
            result = canvas
        else:
            yo, xo = (nh-h)//2, (nw-w)//2
            big = cv2.resize(result, (nw, nh))
            result = big[yo:yo+h, xo:xo+w]

    if settings['proj_flip_h'] and settings['proj_flip_v']:
        result = cv2.flip(result, -1)
    elif settings['proj_flip_h']:
        result = cv2.flip(result, 1)
    elif settings['proj_flip_v']:
        result = cv2.flip(result, 0)

    r = settings['proj_rotate']
    if r == 90:   result = cv2.rotate(result, cv2.ROTATE_90_CLOCKWISE)
    elif r == 180: result = cv2.rotate(result, cv2.ROTATE_180)
    elif r == 270: result = cv2.rotate(result, cv2.ROTATE_90_COUNTERCLOCKWISE)

    h, w = result.shape[:2]
    if settings['show_grid']:
        for i in range(0, w, w//6): cv2.line(result, (i,0), (i,h), (0,100,0), 1)
        for i in range(0, h, h//6): cv2.line(result, (0,i), (w,i), (0,100,0), 1)
    if settings['show_crosshair']:
        cx, cy = w//2, h//2
        cv2.line(result, (cx-40,cy), (cx+40,cy), (0,255,0), 2)
        cv2.line(result, (cx,cy-40), (cx,cy+40), (0,255,0), 2)
        cv2.circle(result, (cx,cy), 20, (0,255,0), 1)

    return result


# ── API Routes ────────────────────────────────────────────────────────────────

@app.route("/process", methods=["POST"])
def process():
    global latest_processed
    data = np.frombuffer(request.data, dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        return "bad image", 400
    latest_processed = process_frame(frame)
    _, jpeg = cv2.imencode(".jpg", latest_processed, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(jpeg.tobytes(), mimetype="image/jpeg")


@app.route("/live_feed")
def live_feed():
    def gen():
        while True:
            if latest_processed is not None:
                _, jpeg = cv2.imencode(".jpg", latest_processed, [cv2.IMWRITE_JPEG_QUALITY, 85])
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + jpeg.tobytes() + b"\r\n")
            time.sleep(0.05)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/mode/<int:m>")
def set_mode(m): settings['mode'] = max(0, min(5, m)); return jsonify(settings)

@app.route("/clahe/<int:v>")
def set_clahe(v): settings['clahe_clip'] = max(1.0, min(20.0, v/10.0)); return jsonify(settings)

@app.route("/sharpen/<int:v>")
def set_sharpen(v): settings['sharpen'] = max(1.0, min(5.0, v/10.0)); return jsonify(settings)

@app.route("/gamma/<int:v>")
def set_gamma(v): settings['gamma'] = max(0.5, min(3.0, v/10.0)); return jsonify(settings)

@app.route("/bilateral/<int:v>")
def set_bilateral(v):
    settings['bilateral_d'] = max(5, min(25, v))
    settings['bilateral_sigma'] = v * 5
    return jsonify(settings)

@app.route("/morphology/<int:v>")
def set_morphology(v): settings['morphology'] = max(3, min(15, v)); return jsonify(settings)

@app.route("/proj/brightness/<int:v>")
def set_pb(v): settings['proj_brightness'] = max(5, min(30, v))/10.0; return jsonify(settings)

@app.route("/proj/contrast/<int:v>")
def set_pc(v): settings['proj_contrast'] = max(5, min(30, v))/10.0; return jsonify(settings)

@app.route("/proj/invert/<int:v>")
def set_pi(v): settings['proj_invert'] = bool(v); return jsonify(settings)

@app.route("/proj/zoom/<int:v>")
def set_pz(v): settings['proj_zoom'] = max(50, min(200, v)); return jsonify(settings)

@app.route("/proj/flip_h/<int:v>")
def set_fh(v): settings['proj_flip_h'] = bool(v); return jsonify(settings)

@app.route("/proj/flip_v/<int:v>")
def set_fv(v): settings['proj_flip_v'] = bool(v); return jsonify(settings)

@app.route("/proj/rotate/<int:v>")
def set_pr(v): settings['proj_rotate'] = v if v in [0,90,180,270] else 0; return jsonify(settings)

@app.route("/proj/crosshair/<int:v>")
def set_cross(v): settings['show_crosshair'] = bool(v); return jsonify(settings)

@app.route("/proj/grid/<int:v>")
def set_grid(v): settings['show_grid'] = bool(v); return jsonify(settings)

@app.route("/proj/color/<string:c>")
def set_color(c):
    if c in ['green','cyan','white','amber','red']:
        settings['proj_color'] = c
    return jsonify(settings)


# ── Control Panel UI ──────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>⚡ Vein Cloud Processor</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');
  :root {
    --bg:#050a0f; --panel:#0a1520; --border:#0f3050;
    --accent:#00e5ff; --accent2:#00ff88; --warn:#ff6b35;
    --text:#c8e8f0; --dim:#4a7090; --proj:#ffe066;
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body { background:var(--bg); color:var(--text); font-family:'Rajdhani',sans-serif; min-height:100vh; padding:16px; }
  .app { max-width:1200px; margin:0 auto; }
  header {
    display:flex; align-items:center; justify-content:space-between;
    padding:12px 20px; border:1px solid var(--border);
    background:rgba(0,229,255,0.04); margin-bottom:16px; border-radius:4px;
  }
  header h1 { font-size:1.3rem; font-weight:700; letter-spacing:3px; color:var(--accent); text-shadow:0 0 20px var(--accent); text-transform:uppercase; }
  .badge { font-family:'Share Tech Mono',monospace; font-size:0.75rem; padding:4px 10px; border-radius:3px; border:1px solid; color:var(--accent2); border-color:var(--accent2); }
  .feed-row { display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:16px; }
  .feed-panel { position:relative; border:1px solid var(--border); border-radius:4px; overflow:hidden; background:#000; aspect-ratio:4/3; display:flex; align-items:center; justify-content:center; }
  .feed-panel img { width:100%; height:100%; object-fit:contain; display:block; }
  .feed-label { position:absolute; top:8px; left:8px; background:rgba(0,0,0,0.7); border:1px solid; padding:3px 10px; font-family:'Share Tech Mono',monospace; font-size:0.7rem; letter-spacing:2px; border-radius:2px; color:var(--accent2); border-color:var(--accent2); }
  .waiting { font-family:'Share Tech Mono',monospace; font-size:0.8rem; color:var(--dim); text-align:center; padding:20px; }
  .controls-grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:4px; padding:16px; }
  .panel h2 { font-size:0.72rem; letter-spacing:3px; color:var(--accent); text-transform:uppercase; margin-bottom:12px; padding-bottom:8px; border-bottom:1px solid var(--border); font-family:'Share Tech Mono',monospace; }
  .panel.proj-panel h2 { color:var(--proj); }
  .ctrl-row { display:flex; align-items:center; gap:10px; margin-bottom:10px; }
  .ctrl-row label { width:100px; font-size:0.78rem; color:var(--dim); flex-shrink:0; text-transform:uppercase; letter-spacing:1px; }
  input[type=range] { flex:1; appearance:none; height:4px; background:var(--border); border-radius:2px; outline:none; cursor:pointer; }
  input[type=range]::-webkit-slider-thumb { appearance:none; width:14px; height:14px; background:var(--accent); border-radius:50%; cursor:pointer; box-shadow:0 0 8px var(--accent); }
  .proj-panel input[type=range]::-webkit-slider-thumb { background:var(--proj); box-shadow:0 0 8px var(--proj); }
  .val-display { width:44px; text-align:right; font-family:'Share Tech Mono',monospace; font-size:0.78rem; color:var(--accent); flex-shrink:0; }
  .proj-panel .val-display { color:var(--proj); }
  .mode-btns { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin-bottom:14px; }
  .mode-btn { background:transparent; border:1px solid var(--border); color:var(--dim); padding:7px 4px; font-family:'Rajdhani',sans-serif; font-size:0.75rem; font-weight:600; letter-spacing:1px; cursor:pointer; border-radius:3px; transition:all 0.15s; text-transform:uppercase; }
  .mode-btn:hover { border-color:var(--accent); color:var(--accent); }
  .mode-btn.active { background:rgba(0,229,255,0.15); border-color:var(--accent); color:var(--accent); }
  .toggle-row { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px; }
  .toggle-btn { background:transparent; border:1px solid var(--border); color:var(--dim); padding:5px 12px; font-family:'Share Tech Mono',monospace; font-size:0.72rem; cursor:pointer; border-radius:3px; transition:all 0.15s; }
  .toggle-btn.active { background:rgba(255,224,102,0.15); border-color:var(--proj); color:var(--proj); }
  .color-btns { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px; }
  .color-btn { border:2px solid transparent; padding:5px 12px; font-family:'Share Tech Mono',monospace; font-size:0.72rem; cursor:pointer; border-radius:3px; font-weight:bold; background:rgba(255,255,255,0.05); transition:all 0.15s; }
  .color-btn[data-c=green]{color:#00ff88} .color-btn[data-c=cyan]{color:#00e5ff}
  .color-btn[data-c=amber]{color:#ffe066} .color-btn[data-c=red]{color:#ff4444}
  .color-btn[data-c=white]{color:#fff}
  .color-btn.active { background:rgba(255,255,255,0.12); border-color:currentColor; }
  .rotate-btns { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:10px; }
  .rotate-btn { background:transparent; border:1px solid var(--border); color:var(--dim); padding:5px 10px; font-family:'Share Tech Mono',monospace; font-size:0.72rem; cursor:pointer; border-radius:3px; transition:all 0.15s; }
  .rotate-btn.active { background:rgba(255,224,102,0.15); border-color:var(--proj); color:var(--proj); }
  #stats { font-family:'Share Tech Mono',monospace; font-size:0.72rem; color:var(--accent2); margin-top:8px; text-align:center; }
</style>
</head>
<body>
<div class="app">
<header>
  <h1>⚡ Vein Cloud Processor</h1>
  <span class="badge">☁ RAILWAY CLOUD</span>
</header>

<div class="feed-row">
  <div class="feed-panel">
    <img src="/live_feed" />
    <span class="feed-label">◈ PROCESSED OUTPUT</span>
  </div>
  <div class="feed-panel">
    <div class="waiting">
      Pi sends raw frames here<br><br>
      Cloud processes them<br><br>
      <span id="stats">Waiting for Pi...</span>
    </div>
  </div>
</div>

<div class="controls-grid">
  <div class="panel">
    <h2>📺 View Mode</h2>
    <div class="mode-btns">
      <button class="mode-btn active" onclick="setMode(0,this)">B/W Pure</button>
      <button class="mode-btn" onclick="setMode(1,this)">Inverted</button>
      <button class="mode-btn" onclick="setMode(2,this)">Cyan Map</button>
      <button class="mode-btn" onclick="setMode(3,this)">Green</button>
      <button class="mode-btn" onclick="setMode(4,this)">Edges</button>
      <button class="mode-btn" onclick="setMode(5,this)">Ultra</button>
    </div>
    <h2>🎛️ Image Processing</h2>
    <div class="ctrl-row"><label>Contrast</label><input type="range" min="10" max="200" value="60" oninput="s(this,'clahe',v=>v/10)"><span class="val-display" id="clahe-val">6.0</span></div>
    <div class="ctrl-row"><label>Sharpness</label><input type="range" min="10" max="50" value="25" oninput="s(this,'sharpen',v=>v/10)"><span class="val-display" id="sharpen-val">2.5</span></div>
    <div class="ctrl-row"><label>Brightness</label><input type="range" min="5" max="30" value="15" oninput="s(this,'gamma',v=>v/10)"><span class="val-display" id="gamma-val">1.5</span></div>
    <div class="ctrl-row"><label>Denoise</label><input type="range" min="5" max="25" value="15" oninput="s(this,'bilateral',v=>v)"><span class="val-display" id="bilateral-val">15</span></div>
    <div class="ctrl-row"><label>Vein Thick</label><input type="range" min="3" max="15" value="5" oninput="s(this,'morphology',v=>v)"><span class="val-display" id="morphology-val">5</span></div>
  </div>

  <div class="panel proj-panel">
    <h2>🎯 Projection Settings</h2>
    <div class="ctrl-row"><label>Brightness</label><input type="range" min="5" max="30" value="10" oninput="s(this,'proj/brightness',v=>v/10)"><span class="val-display" id="proj_brightness-val">1.0</span></div>
    <div class="ctrl-row"><label>Contrast</label><input type="range" min="5" max="30" value="10" oninput="s(this,'proj/contrast',v=>v/10)"><span class="val-display" id="proj_contrast-val">1.0</span></div>
    <div class="ctrl-row"><label>Zoom %</label><input type="range" min="50" max="200" value="100" oninput="s(this,'proj/zoom',v=>v+'%')"><span class="val-display" id="proj_zoom-val">100%</span></div>
    <h2 style="margin-top:12px">🎨 Color</h2>
    <div class="color-btns">
      <button class="color-btn active" data-c="green" onclick="setColor('green',this)">GREEN</button>
      <button class="color-btn" data-c="cyan" onclick="setColor('cyan',this)">CYAN</button>
      <button class="color-btn" data-c="amber" onclick="setColor('amber',this)">AMBER</button>
      <button class="color-btn" data-c="red" onclick="setColor('red',this)">RED</button>
      <button class="color-btn" data-c="white" onclick="setColor('white',this)">WHITE</button>
    </div>
    <h2 style="margin-top:12px">🔄 Orientation</h2>
    <div class="toggle-row">
      <button class="toggle-btn" id="flip-h-btn" onclick="toggleFlip('h')">↔ FLIP H</button>
      <button class="toggle-btn" id="flip-v-btn" onclick="toggleFlip('v')">↕ FLIP V</button>
    </div>
    <div class="rotate-btns">
      <button class="rotate-btn active" onclick="setRotate(0,this)">0°</button>
      <button class="rotate-btn" onclick="setRotate(90,this)">90°</button>
      <button class="rotate-btn" onclick="setRotate(180,this)">180°</button>
      <button class="rotate-btn" onclick="setRotate(270,this)">270°</button>
    </div>
    <h2 style="margin-top:12px">📐 Calibration</h2>
    <div class="toggle-row">
      <button class="toggle-btn" id="crosshair-btn" onclick="toggleOverlay('crosshair')">⊕ CROSSHAIR</button>
      <button class="toggle-btn" id="grid-btn" onclick="toggleOverlay('grid')">⊞ GRID</button>
      <button class="toggle-btn" id="invert-btn" onclick="toggleInvert()">◑ INVERT</button>
    </div>
  </div>
</div>
</div>

<script>
  let flipH=false, flipV=false, frameCount=0, lastStatTime=Date.now();

  function fetch_(url){ fetch(url).catch(()=>{}); }

  function s(el, endpoint, fmt){
    const val = fmt(parseFloat(el.value));
    const key = endpoint.startsWith('proj/') ? 'proj_'+endpoint.split('/')[1] : endpoint;
    const disp = document.getElementById(key+'-val');
    if(disp) disp.textContent = typeof val==='number'
      ? val.toFixed(['bilateral','morphology'].some(k=>endpoint.includes(k))?0:1)
      : val;
    fetch_('/'+endpoint+'/'+el.value);
  }

  function setMode(m,btn){
    document.querySelectorAll('.mode-btn').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active'); fetch_('/mode/'+m);
  }
  function setColor(c,btn){
    document.querySelectorAll('.color-btn').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active'); fetch_('/proj/color/'+c);
  }
  function toggleFlip(axis){
    if(axis==='h'){ flipH=!flipH; document.getElementById('flip-h-btn').classList.toggle('active',flipH); fetch_('/proj/flip_h/'+(flipH?1:0)); }
    else{ flipV=!flipV; document.getElementById('flip-v-btn').classList.toggle('active',flipV); fetch_('/proj/flip_v/'+(flipV?1:0)); }
  }
  function setRotate(deg,btn){
    document.querySelectorAll('.rotate-btn').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active'); fetch_('/proj/rotate/'+deg);
  }
  function toggleOverlay(type){
    const btn=document.getElementById(type+'-btn');
    const active=!btn.classList.contains('active');
    btn.classList.toggle('active',active); fetch_('/proj/'+type+'/'+(active?1:0));
  }
  function toggleInvert(){
    const btn=document.getElementById('invert-btn');
    const active=!btn.classList.contains('active');
    btn.classList.toggle('active',active); fetch_('/proj/invert/'+(active?1:0));
  }

  // FPS counter
  const img = document.querySelector('.feed-panel img');
  img.addEventListener('load', ()=>{
    frameCount++;
    const now = Date.now();
    if(now - lastStatTime >= 2000){
      const fps = (frameCount/((now-lastStatTime)/1000)).toFixed(1);
      document.getElementById('stats').textContent = fps+' fps — Pi connected ✓';
      frameCount=0; lastStatTime=now;
    }
  });
</script>
</body>
</html>""")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, threaded=True, debug=False)