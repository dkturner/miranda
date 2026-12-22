from collections import deque
from datetime import datetime
from functools import lru_cache
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .caramel import phrases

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


@lru_cache(maxsize=256)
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


def fit_lines(text, face, width, limit):
    lines = wrap(text, face, width)
    visible = lines[:limit]
    for i, line in enumerate(visible):
        if face.getlength(line) > width or (i == limit-1 and len(lines) > limit):
            lo, hi = 0, len(line)
            while lo < hi:
                mid = (lo+hi+1)//2
                if face.getlength(line[:mid] + "…") <= width:
                    lo = mid
                else:
                    hi = mid-1
            visible[i] = line[:lo].rstrip() + "…"
    return visible


class Overlay:
    def __init__(self, camera_label):
        self.camera_label = camera_label
        self.entries = deque(maxlen=32)
        self.active_tasks = []
        self.log_position = None
        self.log_end = self.log_page = 0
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

    def scroll_activity(self, pages):
        position = self.log_end if self.log_position is None else self.log_position
        position = self.log_end if pages is None else max(0, position + pages * self.log_page)
        self.log_position = None if position >= self.log_end else position
        self.version += 1

    def update(self, packet, camera_error):
        if packet["error"]:
            raise RuntimeError(packet["error"])
        if self.status != camera_error:
            self.status = camera_error
            self.version += 1
        if self.active_tasks != packet["active_tasks"]:
            self.active_tasks = packet["active_tasks"]
            self.version += 1
        for seq, stamp, kind, text in packet["events"]:
            self.event_id = seq
            self.entries.append((datetime.fromtimestamp(stamp).strftime("%H:%M:%S"), kind, text))
            if kind == "heard":
                self.captions.clear()
                self.caption = ""
                self.caption_until = 0
            elif kind in ("speech","caption"):
                self.captions.extend(phrases(text))
            self.version += 1
        if packet["frame"]:
            self.frame_id, stamp, pixels = packet["frame"]
            self.image = Image.frombytes("RGB", (320, 180), pixels)
            self.frame_time = datetime.fromtimestamp(stamp).strftime("%H:%M:%S")
            self.version += 1
        now = time.monotonic()
        if now >= self.caption_until and (self.captions or self.caption):
            self.caption = self.captions.popleft() if self.captions else ""
            self.caption_until = now + max(2.5, len(self.caption)/14)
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
        compact = height < 500
        d.text((left, 10 if compact else 22), "Activity", font=font(22, True), fill=INK)
        header_line = 41 if compact else 61
        d.line((left, header_line, right, header_line), fill=LINE)
        preview_w = right-left
        preview_h = min(round(preview_w*9/16), max(24, height//4))
        preview_y = height-pad-preview_h
        d.text((left, preview_y-30), self.camera_label, font=font(14, True), fill=MINT)
        d.text((right, preview_y-30), self.frame_time, anchor="rt", font=font(12), fill=MUTED)
        d.rectangle((left, preview_y, right, height-pad), fill="#0c1619")
        if self.image is not None:
            image_w = min(preview_w, round(preview_h*16/9))
            img.paste(self.image.resize((image_w, preview_h), Image.Resampling.BILINEAR),
                      (left+(preview_w-image_w)//2, preview_y))
        if self.status or self.image is None:
            d.rectangle((left, height-pad-28, right, height-pad), fill="#203035")
            d.text((left+8, height-pad-23), self.status or "Waiting for frame", font=font(14), fill=INK)

        # Anchor the task list above the camera and give unused rows back to Activity.
        log_top = header_line + (8 if compact else 16)
        tasks_bottom = preview_y - (35 if compact else 47)
        row_face, id_face = font(13 if compact else 14), font(12)
        column = max((id_face.getlength(f"#{task_id}") for task_id, _ in self.active_tasks), default=0)
        goal_x = left + round(column) + 10
        line_h = 15 if compact else 17
        row_gap = 3 if compact else 5
        limit = 2 if tasks_bottom-log_top >= 120 + len(self.active_tasks)*(2*line_h+row_gap) else 1
        rows = [(task_id, fit_lines(goal, row_face, right-goal_x, limit)) for task_id, goal in self.active_tasks]
        rows_height = sum(len(lines)*line_h+row_gap for _, lines in rows) or line_h
        tasks_top = tasks_bottom - rows_height - 29
        d.line((left, tasks_top, right, tasks_top), fill=LINE)
        d.text((left, tasks_top+5), "Active tasks", font=font(15, True), fill=INK)
        y = tasks_top + 29
        if not rows:
            d.text((left, y), "No active tasks", font=row_face, fill=MUTED)
        for task_id, lines in rows:
            d.text((left, y+1), f"#{task_id}", font=id_face, fill=MINT)
            for line in lines:
                d.text((goal_x, y), line, font=row_face, fill=INK)
                y += line_h
            y += row_gap

        face = font(15)
        space = max(1, tasks_top-log_top)
        blocks = [(stamp, kind, wrap(text, face, preview_w-3)) for stamp, kind, text in self.entries]
        self.log_end = max(0, sum(37+20*len(lines) for _, _, lines in blocks)-space)
        self.log_page = max(20, space-20)
        if self.log_end:
            d.text((right, 16 if compact else 31), "PgUp / PgDn", anchor="rt", font=font(11), fill=MUTED)
        position = self.log_end if self.log_position is None else min(self.log_position, self.log_end)
        log = Image.new("RGBA", (preview_w, space), PANEL)
        ink = ImageDraw.Draw(log)
        y = -position
        for stamp, kind, lines in blocks:
            block_h = 37+20*len(lines)
            if y >= space:
                break
            if y+block_h > 0:
                ink.text((0, y), kind.upper(), font=font(11, True), fill=COLORS.get(kind, MINT))
                ink.text((preview_w, y), stamp, anchor="rt", font=font(11), fill=MUTED)
                for i, line in enumerate(lines):
                    top = y+19+i*20
                    if -20 < top < space:
                        ink.text((0, top), line, font=face, fill=INK)
            y += block_h
        img.paste(log, (left, log_top))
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
