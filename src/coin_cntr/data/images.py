"""Shared helpers for opening source images consistently.

Phone-camera JPEGs often carry an EXIF orientation tag that describes how the
stored pixels should be rotated *before* they are displayed. The annotation
tools used to build the datasets display the correctly-oriented image, so the
bounding boxes are expressed in that **oriented** pixel space. Everywhere we open
a source image for cropping/augmentation we must therefore apply the EXIF
orientation too, so the image's pixel space matches the coordinate space of the
boxes. Otherwise (e.g. a 4000x3000 landscape JPEG with orientation 6 that
displays as a 3000x4000 portrait) every box is rotated 90 degrees away from the
actual coin, which produces empty crops, crops with the wrong coin, and coins
cut in half.

These helpers are the single place that decides how an image is opened and what
its dimensions are, so the reader (which turns annotations into pixel boxes) and
the dataset (which crops those boxes) always agree on the coordinate space.
"""

from __future__ import annotations

from PIL import Image, ImageOps

#: EXIF orientation values that swap the image's width and height (the 90-degree
#: rotations / transposes). See the EXIF Orientation spec (values 1..8).
_ROTATED_ORIENTATIONS = {5, 6, 7, 8}


def image_size(path) -> tuple[int, int]:
    """Return the EXIF-oriented size of an image without decoding its pixels.

    For an image with orientation 6 (rotate 90 degrees) this returns
    ``(height, width)`` of the stored file, i.e. the dimensions of the image as
    it is displayed — the space the bounding boxes were annotated in.
    """
    with Image.open(path) as im:
        w, h = im.size
        if im.getexif().get(274, 1) in _ROTATED_ORIENTATIONS:
            w, h = h, w
        return w, h


def open_image(path) -> Image.Image:
    """Open an image as RGB, applying its EXIF orientation.

    The returned image is in the display orientation, so its pixel space matches
    the space the annotation boxes were created in.
    """
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")
