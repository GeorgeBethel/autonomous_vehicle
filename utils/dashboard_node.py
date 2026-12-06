#!/usr/bin/env python3
"""
Web dashboard: the camera image with every segmentation mask drawn on top.

Run it on the robot next to the segmentation node:
    python3 dashboard_node.py                      # camera topic /camera/color/image_raw
    python3 dashboard_node.py /my/camera/topic
Then open  http://<robot-ip>:8080  in a browser on the same network.

It subscribes to every /road_seg/<class>_mask topic it finds (new ones are picked up
automatically), so it shows whatever classes the segmentation node publishes.
No extra packages needed: uses Python's built-in web server.
"""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

# ---------------- Settings ----------------
CAMERA_TOPIC = sys.argv[1] if len(sys.argv) > 1 else "/camera/color/image_raw"
MASK_PREFIX = "/road_seg/"
MASK_SUFFIX = "_mask"
SKIP_TOPICS = {"/road_seg/label_mask"}
PORT = 8080
STREAM_FPS = 15           # dashboard frame rate (lower = less CPU on the robot)
JPEG_QUALITY = 75
MASK_STALE_S = 1.0        # masks older than this are not drawn
DEFAULT_ALPHA = 0.45      # mask opacity
DEFAULT_MODE = "grid"     # "grid" (all views in one video), "overlay", "camera" or "masks"
GRID_TILE_WIDTH = 320     # width of each tile in the grid view
GRID_COLUMNS = 4          # tiles per row in the grid view

# Colours per class (matched by substring of the class name); others get a palette colour
CLASS_COLORS = [
    ("drivable", "#22c55e"),
    ("left lane", "#3b82f6"),
    ("right lane", "#a855f7"),
    ("crosswalk", "#f97316"),
    ("person", "#ec4899"),
    ("stop sign", "#dc2626"),
    ("red traffic light", "#ff1f1f"),
    ("yellow traffic light", "#facc15"),
    ("green traffic light", "#84cc16"),
    ("no parking", "#06b6d4"),
]
PALETTE = ["#f43f5e", "#14b8a6", "#eab308", "#8b5cf6", "#0ea5e9", "#f59e0b", "#10b981"]


def hex_to_bgr(h):
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def color_for(name, used=[0]):
    for key, col in CLASS_COLORS:
        if key in name:
            return col
    col = PALETTE[used[0] % len(PALETTE)]
    used[0] += 1
    return col


def image_to_bgr(msg):
    """Convert a sensor_msgs/Image to a BGR uint8 array (no cv_bridge needed)."""
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}
    enc = msg.encoding.lower()
    if enc not in channels:
        raise ValueError(f"Unsupported image encoding '{msg.encoding}'")
    c = channels[enc]
    buf = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    img = buf[:, :msg.width * c].reshape(msg.height, msg.width, c)
    if enc == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if enc == "mono8":
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    return img.copy()


def mask_from_msg(msg):
    buf = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    return buf[:, :msg.width] > 0


# ---------------- Shared state (ROS callbacks <-> web server) ----------------
class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.new_jpeg = threading.Condition(self.lock)
        self.frame, self.frame_t = None, 0.0
        self.masks = {}            # name -> (bool mask, time)
        self.colors = {}           # name -> "#rrggbb"
        self.jpeg, self.jpeg_id = None, 0
        self.stats = {}            # name -> {"pct": float, "fresh": bool}
        self.fps = 0.0
        self.clients = 0
        self.last_request = 0.0
        self.settings = {"alpha": DEFAULT_ALPHA, "mode": DEFAULT_MODE, "labels": True, "hidden": set()}


S = State()


def compose(frame, masks, colors, settings, now):
    """Draw the masks on the frame. Returns (BGR image, stats)."""
    h, w = frame.shape[:2]
    mode = settings["mode"]
    out = np.zeros_like(frame) if mode == "masks" else frame.copy()
    stats, drawn = {}, []
    for name, (m, t) in masks.items():
        fresh = now - t <= MASK_STALE_S
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        area = int(np.count_nonzero(m)) if fresh else 0
        stats[name] = {"pct": round(100.0 * area / (h * w), 1), "fresh": fresh}
        if area and mode != "camera" and name not in settings["hidden"]:
            drawn.append((area, name, m))

    if not drawn:
        return out, stats

    drawn.sort(key=lambda d: -d[0])                  # big areas first, small objects on top
    layer = out.copy()
    any_mask = np.zeros((h, w), bool)
    for _, name, m in drawn:
        layer[m] = hex_to_bgr(colors[name])
        any_mask |= m
    a = 1.0 if mode == "masks" else float(settings["alpha"])
    blended = cv2.addWeighted(out, 1.0 - a, layer, a, 0)
    out[any_mask] = blended[any_mask]

    for _, name, m in drawn:
        col = hex_to_bgr(colors[name])
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, col, 2)
        if settings["labels"] and contours:
            x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
            label = f"{name} {stats[name]['pct']}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(y, th + 6)
            x = max(0, min(x, w - tw - 6))           # keep the label inside the image
            cv2.rectangle(out, (x, ty - th - 6), (x + tw + 6, ty), col, -1)
            cv2.putText(out, label, (x + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 0), 1, cv2.LINE_AA)
    return out, stats


TITLE_BAR = 22


def tile_title(img, text, color=None):
    """Adds a dark title bar above a tile (so it never hides the image), with an optional colour swatch."""
    bar = TITLE_BAR
    img = np.vstack([np.full((bar, img.shape[1], 3), (20, 20, 24), np.uint8), img])
    x = 6
    if color is not None:
        cv2.rectangle(img, (6, 5), (18, 17), color, -1)
        x = 24
    cv2.putText(img, text, (x, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 240), 1, cv2.LINE_AA)
    return img


def compose_grid(frame, masks, colors, settings, now):
    """One video with every view: overlay, raw camera, then one tile per class mask."""
    h, w = frame.shape[:2]
    tw = GRID_TILE_WIDTH
    th = int(round(h * tw / w))
    small = lambda img: cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)

    overlay, stats = compose(frame, masks, colors, {**settings, "mode": "overlay"}, now)
    tiles = [tile_title(small(overlay), "Overlay (all detections)"),
             tile_title(small(frame.copy()), "Raw camera")]

    for name in sorted(colors):
        if name in settings["hidden"]:
            continue
        col = hex_to_bgr(colors[name])
        tile = np.zeros((th, tw, 3), np.uint8)
        st = stats.get(name, {"pct": 0.0, "fresh": False})
        entry = masks.get(name)
        if entry is not None and st["fresh"]:
            m = cv2.resize(entry[0].astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
            tile[m] = col
        label = f"{name}  {st['pct']}%" if st["fresh"] else f"{name}  (no data)"
        if st["fresh"] and st["pct"] == 0:
            cv2.putText(tile, "not detected", (tw // 2 - 50, th // 2 + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 110, 120), 1, cv2.LINE_AA)
        tiles.append(tile_title(tile, label, col))

    cols = max(1, min(GRID_COLUMNS, len(tiles)))
    rows = (len(tiles) + cols - 1) // cols
    gap = 4
    th2 = th + TITLE_BAR
    canvas = np.full((rows * th2 + (rows - 1) * gap, cols * tw + (cols - 1) * gap, 3), 40, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        y, x = r * (th2 + gap), c * (tw + gap)
        canvas[y:y + th2, x:x + tw] = t
    return canvas, stats


def composer_loop():
    """Builds the dashboard image at STREAM_FPS while someone is watching."""
    period = 1.0 / STREAM_FPS
    n, t_fps = 0, time.time()
    while True:
        t0 = time.time()
        with S.lock:
            watching = S.clients > 0 or t0 - S.last_request < 3.0
            frame = S.frame
            masks = dict(S.masks)
            colors = dict(S.colors)
            settings = {**S.settings, "hidden": set(S.settings["hidden"])}
        if watching and frame is not None:
            builder = compose_grid if settings["mode"] == "grid" else compose
            img, stats = builder(frame, masks, colors, settings, time.monotonic())
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            n += 1
            if t0 - t_fps >= 1.0:
                fps, n, t_fps = n / (t0 - t_fps), 0, t0
            else:
                fps = None
            with S.lock:
                if ok:
                    S.jpeg, S.jpeg_id = jpg.tobytes(), S.jpeg_id + 1
                S.stats = stats
                if fps is not None:
                    S.fps = round(fps, 1)
                S.new_jpeg.notify_all()
        time.sleep(max(0.0, period - (time.time() - t0)))


# ---------------- Web page ----------------
PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Robot vision dashboard</title>
<style>
  :root { --bg:#0f1115; --panel:#181b22; --line:#2a2f3a; --text:#e6e8ee; --muted:#8b93a5; --ok:#22c55e; --bad:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:14px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
  header { display:flex; align-items:center; gap:16px; padding:12px 20px; border-bottom:1px solid var(--line); }
  header h1 { font-size:16px; margin:0; font-weight:600; }
  .pill { display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px;
          background:var(--panel); border:1px solid var(--line); color:var(--muted); font-size:12px; }
  .dot { width:8px; height:8px; border-radius:50%; background:var(--bad); }
  .dot.ok { background:var(--ok); }
  main { display:grid; grid-template-columns:minmax(0,1fr) 300px; gap:16px; padding:16px 20px; }
  @media (max-width:900px) { main { grid-template-columns:1fr; } }
  .view { background:#000; border:1px solid var(--line); border-radius:10px; overflow:hidden;
          display:flex; align-items:center; justify-content:center; min-height:240px; }
  .view img { width:100%; height:auto; display:block; }
  aside { display:flex; flex-direction:column; gap:16px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px; }
  .card h2 { font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin:0 0 10px; }
  .row { display:flex; align-items:center; justify-content:space-between; gap:10px; margin:8px 0; }
  select, input[type=range] { width:60%; }
  select { background:var(--bg); color:var(--text); border:1px solid var(--line); border-radius:6px; padding:4px; }
  .cls { display:grid; grid-template-columns:18px 12px 1fr 46px; align-items:center; gap:8px; padding:6px 0;
         border-top:1px solid var(--line); }
  .cls:first-child { border-top:none; }
  .sw { width:12px; height:12px; border-radius:3px; }
  .name { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .name.off { color:var(--muted); }
  .bar { grid-column:3 / 5; height:4px; background:var(--line); border-radius:2px; overflow:hidden; margin-top:-2px; }
  .bar > div { height:100%; }
  .pct { text-align:right; font-variant-numeric:tabular-nums; color:var(--muted); }
  .pct.on { color:var(--text); font-weight:600; }
  .empty { color:var(--muted); }
</style>
</head>
<body>
<header>
  <h1>Robot vision dashboard</h1>
  <span class="pill"><span id="camdot" class="dot"></span><span id="cam">camera</span></span>
  <span class="pill" id="fps">0 fps</span>
</header>
<main>
  <div class="view"><img id="stream" src="/stream" alt="camera stream"></div>
  <aside>
    <div class="card">
      <h2>View</h2>
      <div class="row"><label for="mode">Mode</label>
        <select id="mode">
          <option value="grid">All views (grid)</option>
          <option value="overlay">Camera + masks</option>
          <option value="camera">Camera only</option>
          <option value="masks">Masks only</option>
        </select></div>
      <div class="row"><label for="alpha">Opacity</label>
        <input id="alpha" type="range" min="0.1" max="1" step="0.05"></div>
      <div class="row"><label for="labels">Labels</label><input id="labels" type="checkbox"></div>
    </div>
    <div class="card">
      <h2>Detections</h2>
      <div id="classes"><div class="empty">Waiting for /road_seg masks&hellip;</div></div>
    </div>
  </aside>
</main>
<script>
  const $ = id => document.getElementById(id);
  let hidden = new Set(), initialised = false;

  function send(params) { fetch('/set?' + new URLSearchParams(params)); }
  $('mode').onchange  = e => send({mode: e.target.value});
  $('alpha').oninput  = e => send({alpha: e.target.value});
  $('labels').onchange = e => send({labels: e.target.checked ? 1 : 0});

  function toggle(name, on) {
    on ? hidden.delete(name) : hidden.add(name);
    send({hidden: [...hidden].join(',')});
  }

  async function poll() {
    try {
      const s = await (await fetch('/status')).json();
      if (!initialised) {
        $('mode').value = s.settings.mode; $('alpha').value = s.settings.alpha;
        $('labels').checked = s.settings.labels; hidden = new Set(s.settings.hidden); initialised = true;
      }
      $('fps').textContent = s.fps + ' fps';
      $('camdot').className = 'dot' + (s.camera_age < 1 ? ' ok' : '');
      $('cam').textContent = s.camera_age < 1 ? 'camera live' : 'no camera';
      const names = Object.keys(s.classes).sort();
      if (names.length) {
        $('classes').innerHTML = names.map(n => {
          const c = s.classes[n], on = c.pct > 0, shown = !hidden.has(n);
          return `<div class="cls">
              <input type="checkbox" ${shown ? 'checked' : ''} onchange="toggle('${n}', this.checked)">
              <span class="sw" style="background:${c.color}"></span>
              <span class="name ${on ? '' : 'off'}">${n}${c.fresh ? '' : ' (no data)'}</span>
              <span class="pct ${on ? 'on' : ''}">${c.pct}%</span>
              <div class="bar"><div style="width:${Math.min(100, c.pct)}%;background:${c.color}"></div></div>
            </div>`;
        }).join('');
      }
    } catch (e) { $('cam').textContent = 'dashboard offline'; $('camdot').className = 'dot'; }
    setTimeout(poll, 500);
  }
  poll();
  $('stream').onerror = () => setTimeout(() => { $('stream').src = '/stream?' + Date.now(); }, 1000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass                                   # keep the terminal quiet

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        with S.lock:
            S.last_request = time.time()
        if url.path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode())
        elif url.path == "/status":
            with S.lock:
                body = {
                    "fps": S.fps,
                    "camera_age": round(time.monotonic() - S.frame_t, 2) if S.frame is not None else 1e9,
                    "classes": {n: {**S.stats.get(n, {"pct": 0.0, "fresh": False}), "color": S.colors[n]}
                                for n in S.colors},
                    "settings": {**S.settings, "hidden": sorted(S.settings["hidden"])},
                }
            self._send(200, "application/json", json.dumps(body).encode())
        elif url.path == "/set":
            q = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
            with S.lock:
                if "alpha" in q:
                    S.settings["alpha"] = min(1.0, max(0.05, float(q["alpha"])))
                if q.get("mode") in ("grid", "overlay", "camera", "masks"):
                    S.settings["mode"] = q["mode"]
                if "labels" in q:
                    S.settings["labels"] = q["labels"] == "1"
                if "hidden" in q:
                    S.settings["hidden"] = {n for n in q["hidden"].split(",") if n}
            self._send(200, "text/plain", b"ok")
        elif url.path == "/stream":
            self.stream()
        else:
            self._send(404, "text/plain", b"not found")

    def stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with S.lock:
            S.clients += 1
        last_id = -1
        try:
            while True:
                with S.lock:
                    S.new_jpeg.wait_for(lambda: S.jpeg_id != last_id, timeout=2.0)
                    jpg, last_id = S.jpeg, S.jpeg_id
                if jpg is None:
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                 + f"Content-Length: {len(jpg)}\r\n\r\n".encode() + jpg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with S.lock:
                S.clients -= 1


# ---------------- ROS node ----------------
class Dashboard(Node):
    def __init__(self):
        super().__init__("vision_dashboard")
        self.create_subscription(Image, CAMERA_TOPIC, self.on_camera, qos_profile_sensor_data)
        self.subscribed = set()
        self.create_timer(2.0, self.find_mask_topics)
        self.find_mask_topics()
        self.get_logger().info(f"Camera: {CAMERA_TOPIC}. Dashboard on http://<robot-ip>:{PORT}")

    def on_camera(self, msg):
        try:
            frame = image_to_bgr(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        with S.lock:
            S.frame, S.frame_t = frame, time.monotonic()

    def find_mask_topics(self):
        for topic, types in self.get_topic_names_and_types():
            if (topic in self.subscribed or topic in SKIP_TOPICS or not topic.startswith(MASK_PREFIX)
                    or not topic.endswith(MASK_SUFFIX) or "sensor_msgs/msg/Image" not in types):
                continue
            name = topic[len(MASK_PREFIX):-len(MASK_SUFFIX)].replace("_", " ")
            with S.lock:
                S.colors[name] = color_for(name)
            self.create_subscription(Image, topic, self.make_mask_cb(name), 10)
            self.subscribed.add(topic)
            self.get_logger().info(f"  showing {topic} as '{name}'")

    def make_mask_cb(self, name):
        def cb(msg):
            m = mask_from_msg(msg)
            with S.lock:
                S.masks[name] = (m, time.monotonic())
        return cb


def main():
    rclpy.init()
    node = Dashboard()
    threading.Thread(target=composer_loop, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()