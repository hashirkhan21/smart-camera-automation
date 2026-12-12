"""Make a short preview GIF from the annotated video (for the README / portfolio)."""
import sys
from pathlib import Path

import cv2
from PIL import Image

src = Path(sys.argv[1] if len(sys.argv) > 1 else "output/annotated.mp4")
dst = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/demo.gif")
start_s, end_s, step = 13, 21, 3
cap = cv2.VideoCapture(str(src))
fps = cap.get(cv2.CAP_PROP_FPS) or 20
frames, i = [], 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    if start_s * fps <= i < end_s * fps and i % step == 0:
        frames.append(Image.fromarray(cv2.cvtColor(cv2.resize(f, (400, 300)), cv2.COLOR_BGR2RGB)).quantize(colors=64))
    i += 1
dst.parent.mkdir(parents=True, exist_ok=True)
frames[0].save(dst, save_all=True, append_images=frames[1:], duration=int(1000 * step / fps), loop=0, optimize=True)
print(f"{dst} ({len(frames)} frames, {dst.stat().st_size // 1024} KB)")
