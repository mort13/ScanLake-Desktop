"""Draw the Windows icon and the installer's pictures from the app's own mark.

    uv run python packaging/make_icon.py

Writes into packaging/installer/: scanlake.ico (app exe, installer, uninstaller) and the wizard's
two pictures. The results are committed; run this again only when the logo or its colours change.
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QIODevice, QSize
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter

from scanlake_desktop.ui import style, theme

OUT = Path(__file__).resolve().parent / "installer"
SIZES = (16, 32, 48, 64, 128, 256)  # whole multiples of the logo's 16 px grid
WIZARD_SIZE = (328, 628)  # twice the wizard's 164 x 314, for scaled displays


def logo(size: int) -> QImage:
    image = theme.logo_icon().pixmap(QSize(size, size), 1.0).toImage()
    return image.convertToFormat(QImage.Format.Format_ARGB32)


def png(image: QImage) -> bytes:
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buffer, "PNG"):  # pyright: ignore[reportArgumentType, reportCallIssue]
        raise RuntimeError("Qt could not write the PNG")
    return bytes(buffer.data().data())


def bitmap(image: QImage) -> bytes:
    """An icon's 32-bit bitmap: rows from the bottom up, then an all-opaque mask."""
    size = image.width()
    pixels = bytes(image.constBits())  # B, G, R, A
    stride = size * 4
    rows = [pixels[y * stride : (y + 1) * stride] for y in reversed(range(size))]
    mask = bytes((size + 31) // 32 * 4 * size)
    header = struct.pack("<IiiHHIIiiII", 40, size, size * 2, 1, 32, 0, 0, 0, 0, 0, 0)
    return header + b"".join(rows) + mask


def ico() -> bytes:
    # Only the 256 px picture is a PNG: older icon readers take no other size in that form
    pictures = [png(logo(s)) if s == 256 else bitmap(logo(s)) for s in SIZES]
    directory = struct.pack("<HHH", 0, 1, len(SIZES))
    offset = 6 + 16 * len(SIZES)
    for size, data in zip(SIZES, pictures, strict=True):
        directory += struct.pack(
            "<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(data), offset
        )
        offset += len(data)
    return directory + b"".join(pictures)


def wizard() -> QImage:
    """The last page's tall picture: the mark on the app's background."""
    width, height = WIZARD_SIZE
    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(QColor(style.BG))
    painter = QPainter(image)
    painter.drawImage((width - 256) // 2, (height - 256) // 2, logo(256))
    painter.end()
    return image


def main() -> int:
    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    files = {
        "scanlake.ico": ico(),
        "wizard-small.png": png(logo(256)),
        "wizard.png": png(wizard()),
    }
    for name, data in files.items():
        (OUT / name).write_bytes(data)
        print(f"{OUT / name}: {len(data)} bytes")
    del app
    return 0


if __name__ == "__main__":
    sys.exit(main())
