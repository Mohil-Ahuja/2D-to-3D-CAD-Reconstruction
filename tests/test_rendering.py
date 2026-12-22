import os

from build123d import Box
from PIL import Image

from drawing2part.data_gen.view_renderer import render_views


def test_every_view_is_drawn(tmp_path):
    paths = render_views(Box(10, 20, 30), str(tmp_path), "box")
    assert set(paths) == {"front", "top", "right", "iso"}
    for path in paths.values():
        assert os.path.exists(path)
        image = Image.open(path)
        assert image.size == (256, 256)
        assert image.getextrema() == (0, 255)
