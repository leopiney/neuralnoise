"""What :mod:`neuralnoise.extract` and :mod:`neuralnoise.media` both need to know
about the images of Markdown content: how to find and replace them, how to read one
that a ``data:`` URL embeds, and whether it is big enough to be a figure."""

import base64
import binascii
import io
import re
from collections.abc import Callable

from PIL import Image

# Shorter than this on one side: an icon, an avatar, a tracking pixel or a banner strip.
MIN_SIDE = 120
# A Markdown image ![alt](url "title"): the alt text and the URL.
MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\(\s*([^)\s]*)[^)]*\)")
BLANK_LINES = re.compile(r"\n{3,}")


def replace_media(content: str, replacement: Callable[[re.Match[str]], str]) -> str:
    """Replace each image and video reference of ``content`` with what
    ``replacement`` returns for it, and close the gaps the removed ones leave."""
    return BLANK_LINES.sub("\n\n", MARKDOWN_IMAGE.sub(replacement, content))


def decode_data_url(url: str) -> bytes:
    """Return the body of a base64 ``data:`` URL, or nothing for any other URL."""
    header, _, payload = url.partition(",")
    if not header.endswith(";base64"):
        return b""
    try:
        return base64.b64decode(payload)
    except binascii.Error:
        return b""


def is_figure(data: bytes) -> bool:
    """Whether the image is at least ``MIN_SIDE`` on each side. Pillow only reads its
    header for that."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            return min(image.size) >= MIN_SIDE
    except (OSError, ValueError, Image.DecompressionBombError):
        return False
