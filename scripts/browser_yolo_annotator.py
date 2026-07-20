from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAME = "Rocket Body"
CLASS_ID = 0


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Rocket Body YOLO Annotator</title>
  <style>
    :root { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #1b1f24; }
    body { margin: 0; background: #f4f6f8; }
    header { height: 52px; display: flex; align-items: center; gap: 8px; padding: 0 12px; background: #fff; border-bottom: 1px solid #d6dce5; }
    button { height: 32px; border: 1px solid #aeb7c4; background: #fff; border-radius: 6px; padding: 0 10px; cursor: pointer; }
    button.primary { background: #1769e0; border-color: #1769e0; color: #fff; }
    button.warn { background: #fff7ed; border-color: #e9942f; }
    button:disabled { opacity: .45; cursor: default; }
    main { display: grid; grid-template-columns: 280px 1fr 300px; height: calc(100vh - 52px); }
    aside { overflow: auto; background: #fff; border-right: 1px solid #d6dce5; }
    .right { border-left: 1px solid #d6dce5; border-right: 0; padding: 14px; }
    .file { width: 100%; min-height: 34px; border: 0; border-bottom: 1px solid #edf0f4; background: #fff; text-align: left; padding: 8px 10px; overflow-wrap: anywhere; }
    .file.active { background: #e8f1ff; color: #0d4dae; font-weight: 650; }
    .file.done::after { content: " saved"; color: #0f7a3b; float: right; font-size: 12px; }
    .stage { overflow: auto; padding: 16px; }
    .canvas-wrap { display: inline-block; background: #111; box-shadow: 0 1px 8px rgba(0,0,0,.2); }
    canvas { display: block; max-width: calc(100vw - 620px); max-height: calc(100vh - 92px); cursor: crosshair; }
    .meta { margin-left: auto; color: #556170; font-size: 13px; }
    .hint { color: #4f5b6b; font-size: 13px; line-height: 1.55; }
    .box-row { display: grid; grid-template-columns: 1fr auto; gap: 8px; align-items: center; border-bottom: 1px solid #edf0f4; padding: 8px 0; font-size: 13px; }
    .status { margin-top: 12px; font-size: 13px; line-height: 1.5; }
    .ok { color: #0f7a3b; }
    .error { color: #b42318; }
    code { background: #eef1f5; padding: 1px 4px; border-radius: 4px; }
  </style>
</head>
<body>
  <header>
    <button id="prevBtn">上一张</button>
    <button id="nextBtn">下一张</button>
    <button id="saveBtn" class="primary">保存</button>
    <button id="emptyBtn" class="warn">保存为空</button>
    <button id="undoBtn">撤销框</button>
    <button id="clearBtn">清空</button>
    <span class="meta" id="meta"></span>
  </header>
  <main>
    <aside id="fileList"></aside>
    <section class="stage"><div class="canvas-wrap"><canvas id="canvas"></canvas></div></section>
    <aside class="right">
      <h3>类别：Rocket Body</h3>
      <p class="hint">鼠标拖动给火箭本体画框。只框实体结构：箭体、整流罩、助推器、尾部结构。</p>
      <p class="hint">不要框火焰、烟、强光、发射架、背景。没有可标火箭时点“保存为空”。</p>
      <p class="hint">快捷键：<code>A</code> 上一张，<code>D</code> 下一张，<code>S</code> 保存，<code>Z</code> 撤销。</p>
      <h3>当前框</h3>
      <div id="boxes"></div>
      <div id="status" class="status"></div>
    </aside>
  </main>
<script>
let images = [];
let index = 0;
let img = new Image();
let boxes = [];
let drawing = false;
let start = null;
let current = null;

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const fileList = document.getElementById('fileList');
const boxesEl = document.getElementById('boxes');
const statusEl = document.getElementById('status');
const metaEl = document.getElementById('meta');

function setStatus(text, cls='') {
  statusEl.textContent = text;
  statusEl.className = 'status ' + cls;
}

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function canvasPoint(evt) {
  const rect = canvas.getBoundingClientRect();
  const sx = canvas.width / rect.width;
  const sy = canvas.height / rect.height;
  return { x: (evt.clientX - rect.left) * sx, y: (evt.clientY - rect.top) * sy };
}

function normalizedBox(a, b) {
  const x1 = Math.max(0, Math.min(a.x, b.x));
  const y1 = Math.max(0, Math.min(a.y, b.y));
  const x2 = Math.min(canvas.width, Math.max(a.x, b.x));
  const y2 = Math.min(canvas.height, Math.max(a.y, b.y));
  return { x1, y1, x2, y2 };
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0);
  for (const box of boxes) drawBox(box, '#19c37d');
  if (drawing && current) drawBox(normalizedBox(start, current), '#f97316');
  renderBoxes();
}

function drawBox(box, color) {
  const w = box.x2 - box.x1;
  const h = box.y2 - box.y1;
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(2, Math.round(canvas.width / 300));
  ctx.strokeRect(box.x1, box.y1, w, h);
  ctx.fillStyle = color;
  ctx.font = '16px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.fillText('Rocket Body', box.x1 + 4, Math.max(18, box.y1 - 6));
}

function renderBoxes() {
  boxesEl.innerHTML = '';
  boxes.forEach((box, i) => {
    const row = document.createElement('div');
    row.className = 'box-row';
    row.innerHTML = `<span>#${i + 1}: ${Math.round(box.x2-box.x1)}x${Math.round(box.y2-box.y1)}</span>`;
    const del = document.createElement('button');
    del.textContent = '删除';
    del.onclick = () => { boxes.splice(i, 1); draw(); };
    row.appendChild(del);
    boxesEl.appendChild(row);
  });
}

function renderFiles() {
  fileList.innerHTML = '';
  images.forEach((item, i) => {
    const btn = document.createElement('button');
    btn.className = 'file' + (i === index ? ' active' : '') + (item.has_label ? ' done' : '');
    btn.textContent = `${i + 1}. ${item.name}`;
    btn.onclick = () => loadImage(i);
    fileList.appendChild(btn);
  });
}

async function loadImage(i) {
  index = Math.max(0, Math.min(i, images.length - 1));
  const item = images[index];
  boxes = [];
  current = null;
  setStatus('加载中...');
  const labelData = await api(`/api/labels?name=${encodeURIComponent(item.name)}`);
  boxes = labelData.boxes || [];
  img = new Image();
  img.onload = () => {
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    metaEl.textContent = `${index + 1}/${images.length}  ${item.name}  ${canvas.width}x${canvas.height}`;
    renderFiles();
    draw();
    setStatus(labelData.exists ? '已加载已有标签' : '未保存标签', labelData.exists ? 'ok' : '');
  };
  img.src = `/image/${encodeURIComponent(item.name)}?t=${Date.now()}`;
}

async function save(empty=false) {
  const item = images[index];
  const payload = { name: item.name, boxes: empty ? [] : boxes };
  await api('/api/save', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
  images[index].has_label = true;
  renderFiles();
  setStatus(empty ? '已保存为空标签' : `已保存 ${boxes.length} 个框`, 'ok');
}

canvas.addEventListener('mousedown', evt => {
  drawing = true;
  start = canvasPoint(evt);
  current = start;
});
canvas.addEventListener('mousemove', evt => {
  if (!drawing) return;
  current = canvasPoint(evt);
  draw();
});
window.addEventListener('mouseup', evt => {
  if (!drawing) return;
  drawing = false;
  current = canvasPoint(evt);
  const box = normalizedBox(start, current);
  if ((box.x2 - box.x1) >= 4 && (box.y2 - box.y1) >= 4) boxes.push(box);
  current = null;
  draw();
});

document.getElementById('prevBtn').onclick = () => loadImage(index - 1);
document.getElementById('nextBtn').onclick = () => loadImage(index + 1);
document.getElementById('saveBtn').onclick = () => save(false);
document.getElementById('emptyBtn').onclick = () => save(true);
document.getElementById('undoBtn').onclick = () => { boxes.pop(); draw(); };
document.getElementById('clearBtn').onclick = () => { boxes = []; draw(); };
window.addEventListener('keydown', evt => {
  if (evt.key.toLowerCase() === 'a') loadImage(index - 1);
  if (evt.key.toLowerCase() === 'd') loadImage(index + 1);
  if (evt.key.toLowerCase() === 's') save(false);
  if (evt.key.toLowerCase() === 'z') { boxes.pop(); draw(); }
});

api('/api/images').then(data => {
  images = data.images;
  if (!images.length) {
    setStatus('没有图片', 'error');
    return;
  }
  loadImage(0);
}).catch(err => setStatus(err.message, 'error'));
</script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Browser YOLO annotator for Rocket Body.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--image-dir", default="datasets/rocket_body_manual_v1/train/images")
    parser.add_argument("--label-dir", default="datasets/rocket_body_manual_v1/train/labels")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir).expanduser().resolve()
    label_dir = Path(args.label_dir).expanduser().resolve()
    label_dir.mkdir(parents=True, exist_ok=True)
    if not image_dir.is_dir():
        raise FileNotFoundError(image_dir)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_bytes(HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif parsed.path == "/api/images":
                self._send_json({"images": list_images(image_dir, label_dir)})
            elif parsed.path == "/api/labels":
                name = parse_qs(parsed.query).get("name", [""])[0]
                self._send_json(load_label(image_dir, label_dir, name))
            elif parsed.path.startswith("/image/"):
                name = unquote(parsed.path[len("/image/") :])
                image_path = safe_image_path(image_dir, name)
                mime = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
                self._send_bytes(image_path.read_bytes(), mime)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/save":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            save_label(image_dir, label_dir, payload)
            self._send_json({"ok": True})

        def log_message(self, fmt: str, *args) -> None:
            print(f"{self.address_string()} - {fmt % args}")

        def _send_json(self, payload: dict) -> None:
            self._send_bytes(json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _send_bytes(self, data: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Browser annotator: http://{args.host}:{args.port}/")
    print(f"Images: {image_dir}")
    print(f"Labels: {label_dir}")
    server.serve_forever()


def list_images(image_dir: Path, label_dir: Path) -> list[dict]:
    images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    return [{"name": p.name, "has_label": (label_dir / f"{p.stem}.txt").exists()} for p in images]


def safe_image_path(image_dir: Path, name: str) -> Path:
    path = (image_dir / Path(name).name).resolve()
    if image_dir not in path.parents or not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
        raise FileNotFoundError(name)
    return path


def load_label(image_dir: Path, label_dir: Path, name: str) -> dict:
    image_path = safe_image_path(image_dir, name)
    label_path = label_dir / f"{image_path.stem}.txt"
    width, height = Image.open(image_path).size
    boxes = []
    if label_path.exists():
        with label_path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls, cx, cy, bw, bh = parts
                if int(cls) != CLASS_ID:
                    continue
                cx, cy, bw, bh = float(cx), float(cy), float(bw), float(bh)
                x1 = (cx - bw / 2.0) * width
                y1 = (cy - bh / 2.0) * height
                x2 = (cx + bw / 2.0) * width
                y2 = (cy + bh / 2.0) * height
                boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return {"exists": label_path.exists(), "boxes": boxes}


def save_label(image_dir: Path, label_dir: Path, payload: dict) -> None:
    image_path = safe_image_path(image_dir, str(payload["name"]))
    width, height = Image.open(image_path).size
    label_path = label_dir / f"{image_path.stem}.txt"
    rows = []
    for box in payload.get("boxes", []):
        x1 = max(0.0, min(float(box["x1"]), float(width)))
        y1 = max(0.0, min(float(box["y1"]), float(height)))
        x2 = max(0.0, min(float(box["x2"]), float(width)))
        y2 = max(0.0, min(float(box["y2"]), float(height)))
        if x2 <= x1 or y2 <= y1:
            continue
        cx = ((x1 + x2) / 2.0) / width
        cy = ((y1 + y2) / 2.0) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        rows.append(f"{CLASS_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


if __name__ == "__main__":
    main()
