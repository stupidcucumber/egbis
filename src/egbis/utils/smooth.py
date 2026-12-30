import numpy as np


def gaussian_smooth(image: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth image with a Gaussian filter.

    Parameters
    ----------
    image : np.ndarray
        Image to smooth, of the shape (H, W, C).
    sigma : float
        Standard deviation of the filter in pixels. Zero leaves the image as it is.

    Returns
    -------
    np.ndarray
        Smoothed image of the same shape.
    """
    if sigma <= 0:
        return image

    radius = int(np.ceil(4 * sigma))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-(offsets**2) / (2 * sigma**2))
    kernel /= kernel.sum()

    result = image.astype(np.float64)
    for axis in (0, 1):
        padding = [(0, 0)] * result.ndim
        padding[axis] = (radius, radius)
        padded = np.pad(result, padding, mode="edge")
        result = np.apply_along_axis(np.convolve, axis, padded, kernel, mode="valid")

    return result
