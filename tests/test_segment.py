import numpy as np
import pytest

from egbis.segment import is_mergable, segment
from egbis.types.component import Component
from egbis.utils.graph import calculate_edges_weights
from egbis.utils.smooth import gaussian_smooth

DIRECTIONS = [(0, 1), (1, 0)]
SHAPES = [(8, 8), (16, 8), (8, 16), (1, 12), (12, 1)]


def regions_of(components: dict[int, Component]) -> list[set[tuple[int, int]]]:
    """Return the pixels of every distinct component.

    Parameters
    ----------
    components : dict[int, Component]
        Result of the segmentation.

    Returns
    -------
    list[set[tuple[int, int]]]
        Pixels of each region in the format (y, x).
    """
    distinct = {id(component): component for component in components.values()}
    return [component.nodes for component in distinct.values()]


def component_of(size: int, ind: float) -> Component:
    """Build a component of a given size and internal difference.

    Parameters
    ----------
    size : int
        Number of pixels in the component.
    ind : float
        Internal difference of the component.

    Returns
    -------
    Component
        Component made of a single row of pixels.
    """
    return Component(
        nodes={(0, x) for x in range(size)},
        component_indexes=set(range(size)),
        ind=ind,
    )


@pytest.mark.parametrize("shape", SHAPES)
def test_every_pixel_belongs_to_exactly_one_region(shape: tuple[int, int]) -> None:
    """Check that regions cover the image without overlapping.

    Parameters
    ----------
    shape : tuple[int, int]
        Shape of the image in the format (H, W).
    """
    height, width = shape
    image = np.random.RandomState(seed=0).randint(0, 255, (height, width, 3))

    regions = regions_of(segment(image, DIRECTIONS, k=50))

    pixels = [pixel for region in regions for pixel in region]
    assert sorted(pixels) == [(y, x) for y in range(height) for x in range(width)]


@pytest.mark.parametrize("shape", [(8, 8), (16, 8), (8, 16)])
def test_two_halves_become_two_regions(shape: tuple[int, int]) -> None:
    """Check that a black and a white half are separated.

    Parameters
    ----------
    shape : tuple[int, int]
        Shape of the image in the format (H, W).
    """
    height, width = shape
    image = np.zeros((height, width, 3))
    image[:, width // 2 :] = 255

    regions = regions_of(segment(image, DIRECTIONS, k=10))

    left = {(y, x) for y in range(height) for x in range(width // 2)}
    right = {(y, x) for y in range(height) for x in range(width // 2, width)}
    assert len(regions) == 2
    assert left in regions
    assert right in regions


def test_edges_of_a_wide_image_connect_neighbouring_pixels() -> None:
    """Check pixel numbering when the width differs from the height."""
    image = np.zeros((2, 3, 3))

    edges = {
        (first, second)
        for first, second, _ in calculate_edges_weights(image, DIRECTIONS)
    }

    assert edges == {(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)}


def test_merge_is_limited_by_the_internal_difference_of_each_component() -> None:
    """Check that a smooth component is not absorbed by a rough one."""
    # With k=10 the limits are 50 + 10/10 = 51 and 0 + 10/10 = 1.
    rough = component_of(size=10, ind=50)
    smooth = component_of(size=10, ind=0)

    assert not is_mergable(rough, smooth, min_connecting_edge_weight=20, k=10)
    assert not is_mergable(smooth, rough, min_connecting_edge_weight=20, k=10)


def test_components_merge_when_the_edge_equals_the_smaller_limit() -> None:
    """Check that the limit itself still allows a merge."""
    rough = component_of(size=10, ind=50)
    smooth = component_of(size=10, ind=0)

    assert is_mergable(rough, smooth, min_connecting_edge_weight=1, k=10)
    assert is_mergable(smooth, rough, min_connecting_edge_weight=1, k=10)


@pytest.mark.parametrize("shape", [(12, 12), (8, 16), (16, 8)])
def test_no_region_is_smaller_than_min_size(shape: tuple[int, int]) -> None:
    """Check that small regions are joined and no pixel is lost.

    Parameters
    ----------
    shape : tuple[int, int]
        Shape of the image in the format (H, W).
    """
    height, width = shape
    image = np.random.RandomState(seed=0).randint(0, 255, (height, width, 3))
    without = regions_of(segment(image, DIRECTIONS, k=50))

    regions = regions_of(segment(image, DIRECTIONS, k=50, min_size=10))

    assert min(len(region) for region in without) < 10
    assert min(len(region) for region in regions) >= 10
    assert sum(len(region) for region in regions) == height * width


def test_joining_keeps_regions_that_are_large_enough() -> None:
    """Check that only the speck is joined, and to the half around it."""
    image = np.zeros((8, 16, 3))
    image[:, 8:] = 255
    image[4, 3] = 90

    without = regions_of(segment(image, DIRECTIONS, k=10))
    regions = regions_of(segment(image, DIRECTIONS, k=10, min_size=5))

    assert sorted(len(region) for region in without) == [1, 63, 64]
    assert sorted(len(region) for region in regions) == [64, 64]


def test_smoothing_spreads_a_point_evenly() -> None:
    """Check that the filter is symmetric and keeps the total brightness."""
    image = np.zeros((21, 31, 3), dtype=np.uint8)
    image[10, 15] = 200

    smoothed = gaussian_smooth(image, sigma=0.8)

    assert smoothed.shape == image.shape
    assert smoothed.sum() == pytest.approx(600)
    assert np.allclose(smoothed, smoothed[::-1])
    assert np.allclose(smoothed, smoothed[:, ::-1])
    assert smoothed[10, 14, 0] / smoothed[10, 15, 0] == pytest.approx(
        np.exp(-1 / (2 * 0.8**2))
    )


def test_smoothing_keeps_a_flat_image_and_its_borders() -> None:
    """Check that the borders are not darkened."""
    image = np.full((6, 9, 3), 120, dtype=np.uint8)

    assert np.allclose(gaussian_smooth(image, sigma=2), 120)


def test_smoothing_reduces_the_number_of_regions_in_a_noisy_image() -> None:
    """Check that segmentation runs on the smoothed image."""
    noise = np.random.RandomState(seed=0).randint(0, 30, (16, 24, 3))

    rough = regions_of(segment(noise, DIRECTIONS, k=20))
    smooth = regions_of(segment(noise, DIRECTIONS, k=20, sigma=0.8))

    assert len(smooth) < len(rough)
