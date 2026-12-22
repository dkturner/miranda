from collections import deque
from datetime import datetime
from functools import lru_cache
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = "#edf2ec"
MUTED = "#9cafa9"
MINT = "#a6d8c1"
PANEL = "#152326"
LINE = "#35474a"
COLORS = {"hypothesis": "#e9ba88", "plan": "#bbadda", "result": MINT, "speech": "#e7d596"}


@lru_cache
def font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def wrap(text, face, width):
    lines = []
    line = ""
    for word in text.split():
        candidate = (line + " " + word).strip()
        if line and face.getlength(candidate) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


class Overlay:
    def __init__(self, camera_label):
        self.camera_label = camera_label
        self.entries = deque(maxlen=32)
        self.captions = deque()
        self.event_id = self.frame_id = 0
        self.image = None
        self.frame_time = ""
        self.caption = ""
        self.caption_until = 0
        self.status = ""
        with Image.open(Path(__file__).with_name("assets")/"files.png") as icon:
            self.files_icon = icon.convert("RGBA").resize((48, 48), Image.Resampling.LANCZOS)
        self.files_error = ""
        self.version = 0

    @staticmethod
    def files_bounds(width, height):
        side = min(370, max(235, int(width*0.32)))
        right, bottom = width-side-16, height-16
        return right-48, bottom-48, right, bottom

    def update(self, packet, camera_error):
        if packet["error"]:
            raise RuntimeError(packet["error"])
        if self.status != camera_error:
            self.status = camera_error
            self.version += 1
        for seq, stamp, kind, text in packet["events"]:
            self.event_id = seq
            self.entries.append((datetime.fromtimestamp(stamp).strftime("%H:%M:%S"), kind, text))
            if kind in ("speech","caption"):
                self.captions.append(text)
            self.version += 1
        if packet["frame"]:
            self.frame_id, stamp, pixels = packet["frame"]
            self.image = Image.frombytes("RGB", (320, 180), pixels)
            self.frame_time = datetime.fromtimestamp(stamp).strftime("%H:%M:%S")
            self.version += 1
        now = time.monotonic()
        if now >= self.caption_until and (self.captions or self.caption):
            self.caption = self.captions.popleft() if self.captions else ""
            self.caption_until = now + max(6, len(self.caption)/14)
            self.version += 1

    def paint(self, width, height):
        img = Image.new("RGBA", (width, height))
        d = ImageDraw.Draw(img)
        pad = 26
        side = min(370, max(235, int(width*0.32)))
        split = width-side
        left, right = split+pad, width-pad
        d.rectangle((split, 0, width, height), fill=PANEL)
        d.line((split, 0, split, height), fill=LINE)
        d.text((pad, 20), "Miranda", font=font(24, True), fill=INK)
        d.text((left, 22), "Activity", font=font(22, True), fill=INK)
        d.line((left, 61, right, 61), fill=LINE)
        preview_w = right-left
        preview_h = round(preview_w*9/16)
        preview_y = height-pad-preview_h
        d.text((left, preview_y-30), self.camera_label, font=font(14, True), fill=MINT)
        d.text((right, preview_y-30), self.frame_time, anchor="rt", font=font(12), fill=MUTED)
        if self.image is not None:
            img.paste(self.image.resize((preview_w, preview_h), Image.Resampling.BILINEAR), (left, preview_y))
        else:
            d.rectangle((left, preview_y, right, height-pad), fill="#0c1619")
        if self.status or self.image is None:
            d.rectangle((left, height-pad-28, right, height-pad), fill="#203035")
            d.text((left+8, height-pad-23), self.status or "Waiting for frame", font=font(14), fill=INK)

        # Retain the newest complete entries, in reading order above the camera.
        bottom = preview_y-50
        face = font(15)
        blocks = []
        space = bottom-80
        for stamp, kind, text in reversed(self.entries):
            lines = wrap(text, face, preview_w-3)
            block_h = 22+20*len(lines)+15
            if block_h > space:
                break
            blocks.append((stamp, kind, lines, block_h))
            space -= block_h
        y = 80
        for stamp, kind, lines, block_h in reversed(blocks):
            d.text((left, y), kind.upper(), font=font(11, True), fill=COLORS.get(kind, MINT))
            d.text((right, y), stamp, anchor="rt", font=font(11), fill=MUTED)
            for i, line in enumerate(lines):
                d.text((left, y+19+i*20), line, font=face, fill=INK)
            y += block_h
        if self.caption:
            face = font(32 if split >= 630 else 25, True)
            button_left = self.files_bounds(width, height)[0]
            lines = wrap(self.caption, face, button_left-4*pad)
            step = face.size+8
            y = height-pad-24-len(lines)*step
            d.rounded_rectangle((pad, y-12, button_left-10, height-pad), radius=8, fill="#132023")
            d.text((2*pad, y), "MIRANDA", font=font(11, True), fill=MINT)
            for i, line in enumerate(lines):
                d.text((2*pad, y+18+i*step), line, font=face, fill=INK)
        x, y, _, _ = self.files_bounds(width, height)
        img.alpha_composite(self.files_icon, (x, y))
        if self.files_error:
            d.text((x+48, y-4), self.files_error, anchor="rb", font=font(13), fill=INK,
                   stroke_width=2, stroke_fill=PANEL)
        return img.tobytes()
