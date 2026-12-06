import cv2
import numpy as np
from numpy.typing import NDArray


def decode_image(data: bytes) -> NDArray[np.uint8]:
    """Decode an encoded image into an RGB array.

    Returns:
        Array of shape (H, W, 3), dtype uint8, RGB.

    Raises:
        ValueError: If data is empty or is not a decodable image.
    """
    if not data:
        raise ValueError("empty image data")
    buffer = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("cannot decode image data")
    return np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
