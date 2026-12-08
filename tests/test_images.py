import base64
import io

import pytest
from PIL import Image

from neuralnoise.images import MIN_SIDE, decode_data_url, is_figure


def png(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height)).save(buffer, "PNG")
    return buffer.getvalue()


def test_decode_data_url_reads_base64() -> None:
    data = png(10, 10)
    url = f"data:image/png;base64,{base64.b64encode(data).decode()}\n"
    assert decode_data_url(url) == data


@pytest.mark.parametrize(
    "url", ["data:image/png,AAAA", "data:image/png;base64,A", "https://x/c.png"]
)
def test_decode_data_url_needs_valid_base64(url: str) -> None:
    assert decode_data_url(url) == b""


def test_is_figure_by_the_shortest_side() -> None:
    assert is_figure(png(MIN_SIDE, 400))
    assert not is_figure(png(MIN_SIDE - 1, 400))
    assert not is_figure(b"not an image")
