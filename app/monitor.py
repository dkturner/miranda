"""Typeset the current service document for the physical ultrawide display."""
from itertools import zip_longest
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageFont

from .overlay import font, wrap


class Monitor:
    size = (480, 204)

    def __init__(self):
        self.document = None
        self.pages = []
        self.version = None
        self.start = 0
        self.body_face = font(30)
        try:
            self.mono = ImageFont.truetype("DejaVuSansMono.ttf", 29)
        except OSError:
            self.mono = font(29)

    def update(self, document, seconds):
        if self.document != document:
            self.document = document
            self.start = seconds
            kind, title, sections = document
            width = self.size[0]-28
            groups = []
            # Show the first page of every source before paging through the
            # excerpts. For completed programs, alternate output and source.
            if kind == 'python':
                sections = reversed(sections)
            for name, url, content in sections:
                if kind == 'web':
                    label = urlsplit(url).hostname if url else ''
                    heading = wrap(name, self.body_face, width)[:2] if name != title else []
                    lines = heading + wrap(content, self.body_face, width)
                    if not lines:
                        lines = wrap(url or name, self.body_face, width)
                elif kind == 'python':
                    label = name
                    lines = []
                    columns = max(1, int(width / self.mono.getlength("0")))
                    for line in content.expandtabs(4).splitlines():
                        lines.extend([line[i:i+columns] for i in range(0, len(line), columns)] or [''])
                    if not lines:
                        lines = ['(no output)']
                else:
                    label = name
                    lines = wrap(content, self.body_face, width)
                groups.append([(label, lines[i:i+3]) for i in range(0, len(lines), 3)])
            self.pages = [page for batch in zip_longest(*groups) for page in batch if page] or [('Desk ready', ['No document open yet.'])]
        page = int((seconds-self.start)/4) % len(self.pages)
        self.version = (document, page)

    def paint(self, width, height):
        kind, title, _ = self.document
        label, lines = self.pages[self.version[1]]
        img = Image.new('RGBA', (width, height), '#102025')
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, width, 49), fill='#214545')
        heading = (title if kind in ('web', 'notebook') else label) or 'Search'

        def clipped(text, face):
            if face.getlength(text) <= width-28:
                return text
            text = text[:72]
            while text and face.getlength(text+'…') > width-28:
                text = text[:-1]
            return text+'…'

        face = font(30, True)
        draw.text((14, 6), clipped(heading, face), font=face, fill='#c4f4df')
        face = self.mono if kind == 'python' else self.body_face
        for i, line in enumerate(lines):
            draw.text((14, 55+i*38), clipped(line, face), font=face, fill='#f2f6ed')
        if kind == 'web':
            draw.text((14, 177), clipped(label, font(18)), font=font(18), fill='#a0c7c0')
        return img.tobytes()
