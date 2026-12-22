"""The desktop folder shared with Miranda's local model."""
import base64
import codecs
from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import stat
from urllib.parse import unquote_to_bytes

from PIL import Image, ImageOps, UnidentifiedImageError


class SharedFiles:
    def __init__(self, path):
        self.path = Path(path).expanduser().absolute()
        self.path.mkdir(parents=True, exist_ok=True)

    def inspect(self, name, offset):
        """Return one directory page, image preview, or range from an ordinary file."""
        try:
            path = Path(os.fsdecode(unquote_to_bytes(name)))
            parts = path.parts
            if path.is_absolute() or ".." in parts or offset < 0:
                raise ValueError("Choose a relative path inside the shared folder and a nonnegative offset")
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with ExitStack() as stack:
                fd = os.open(self.path, flags | os.O_DIRECTORY)
                stack.callback(os.close, fd)
                for i, part in enumerate(parts):
                    fd = os.open(part, flags | (os.O_DIRECTORY if i+1 < len(parts) else 0), dir_fd=fd)
                    stack.callback(os.close, fd)
                info = os.fstat(fd)
                if stat.S_ISDIR(info.st_mode):
                    result = self._directory(fd, offset)
                elif stat.S_ISREG(info.st_mode):
                    result = self._file(fd, info.st_size, offset)
                    result["version"] = f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"
                else:
                    raise ValueError("Only directories and regular files can be inspected")
        except (OSError, ValueError, OverflowError) as exc:
            result = {"error": getattr(exc, "strerror", None) or str(exc)}
        return json.dumps({"path": name or ".", "offset": offset, **result})

    @staticmethod
    def _directory(fd, offset):
        with os.scandir(fd) as entries:
            listing = sorted((SharedFiles._entry_name(entry.name), "folder" if entry.is_dir(follow_symlinks=False) else "file")
                             for entry in entries
                             if entry.is_dir(follow_symlinks=False) or entry.is_file(follow_symlinks=False))
        page = listing[offset:offset+24]
        end = offset + len(page)
        return {"entries": [{"name": name, "kind": kind} for name, kind in page], "total": len(listing),
                "next_offset": end if end < len(listing) else None}

    @staticmethod
    def _entry_name(name):
        # POSIX names can include non-UTF-8 bytes. Give the JSON model a reversible spelling.
        return "".join(f"%{ord(c)-0xdc00:02X}" if 0xdc80 <= ord(c) <= 0xdcff else c
                       for c in name.replace("%", "%25"))

    @staticmethod
    def _file(fd, size, offset):
        data = os.pread(fd, 3072, offset)
        result = {"size_bytes": size}
        if offset == 0 and data and size <= 32*1024*1024:
            # Decode from the open descriptor so a rename cannot redirect a preview.
            with os.fdopen(os.dup(fd), "rb") as stream:
                try:
                    with Image.open(stream, formats=("PNG", "JPEG", "GIF", "WEBP", "BMP", "TIFF")) as image:
                        result["dimensions"] = list(image.size)
                        if image.width*image.height <= 20_000_000:
                            image.thumbnail((896, 896))
                            preview = ImageOps.exif_transpose(image).convert("RGB")
                            out = io.BytesIO()
                            preview.save(out, "JPEG", quality=82)
                            result["image_url"] = "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")
                            return result
                except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
                    pass
        try:
            # Directory offsets count entries; file offsets always count original bytes.
            # Leave an incomplete trailing UTF-8 character for the next page.
            decoder = codecs.getincrementaldecoder("utf-8")()
            text = decoder.decode(data, final=offset+len(data) >= size)
            consumed = len(data)-len(decoder.getstate()[0])
            if any(ord(c) < 32 and c not in "\n\r\t\f" for c in text):
                raise ValueError("binary")
            result["text"] = text
        except (UnicodeDecodeError, ValueError):
            consumed = min(len(data), 512)
            result["hex"] = data[:consumed].hex(" ")
        end = offset + consumed
        result["next_offset"] = end if end < size else None
        return result
