import itertools

import numpy as np
from tqdm import tqdm

from egbis.types.component import Component, ComponentIndex
from egbis.utils.graph import calculate_edges_weights
from egbis.utils.smooth import gaussian_smooth


def is_mergable(
    component_1: Component,
    component_2: Component,
    min_connecting_edge_weight: float,
    k: int,
) -> bool:
    """Check whether the two components can be merged together.

    Parameters
    ----------
    component_1 : Component
        First component to be considered.
    component_2 : Component
        Second component to be considered.
    min_connecting_edge_weight : float
        Minimum weight among edges connecting components.
    k : int
        Customizable parameter for adjusting degree of attention to
        the size of a component.

    Returns
    -------
    bool
        True if components can be merged, False - otherwise.

    Notes
    -----
    To be considered mergable, the minimum internal difference of
    two components must be bigger than difference between them.
    """
    tao_1 = k / len(component_1)
    tao_2 = k / len(component_2)

    return not (
        min_connecting_edge_weight
        > min(component_1.ind + tao_1, component_2.ind + tao_2)
    )


def merge_components(
    components: dict[ComponentIndex, Component],
    component_index_1: ComponentIndex,
    component_index_2: ComponentIndex,
    ind: float,
) -> None:
    """Merge two components and point all their pixels to the result.

    Parameters
    ----------
    components : dict[ComponentIndex, Component]
        Components of the image, changed in place.
    component_index_1 : ComponentIndex
        Index of a pixel in the first component.
    component_index_2 : ComponentIndex
        Index of a pixel in the second component.
    ind : float
        Internal difference of the merged component.
    """
    maximum_index, minimum_index = sorted([component_index_1, component_index_2])

    components[maximum_index].merge(components[minimum_index], ind)

    for component_index in components[minimum_index].component_indexes:
        components[component_index] = components[maximum_index]


def segment(
    image: np.ndarray,
    directions: list[tuple[int, int]],
    k: int = 1,
    sigma: float = 0,
    min_size: int = 0,
) -> dict[ComponentIndex, Component]:
    """Segment image.

    Parameters
    ----------
    image : np.ndarray
        Image to be segmented.
    directions : list[tuple[int, int]]
        Directions of the edges to look for.
    k : int
        Customizable parameter, the higher k the bigger
        components will be. By default, it is 1.
    sigma : float
        Standard deviation of the Gaussian filter applied before the
        segmentation. By default, it is 0 and the image is not smoothed.
    min_size : int
        Components with fewer pixels are joined to a neighbour after the
        segmentation. By default, it is 0 and all components are kept.

    Returns
    -------
    dict[ComponentIndex, Component]
        Components of the image.
    """
    edges_weights = calculate_edges_weights(gaussian_smooth(image, sigma), directions)
    edges_weights.sort(key=lambda item: item[2])

    components: dict[ComponentIndex, Component] = {
        y * image.shape[1]
        + x: Component(nodes={(y, x)}, component_indexes={y * image.shape[1] + x})
        for (y, x) in itertools.product(range(image.shape[0]), range(image.shape[1]))
    }

    for edge_weight in tqdm(edges_weights, total=len(edges_weights)):

        component_index_1, component_index_2, min_connecting_edge_weight = edge_weight

        if components[component_index_1] == components[component_index_2]:
            continue

        if not is_mergable(
            component_1=components[component_index_1],
            component_2=components[component_index_2],
            min_connecting_edge_weight=min_connecting_edge_weight,
            k=k,
        ):
            continue

        merge_components(
            components,
            component_index_1,
            component_index_2,
            ind=min_connecting_edge_weight,
        )

    if min_size > 1:
        for component_index_1, component_index_2, edge_weight in edges_weights:
            component_1 = components[component_index_1]
            component_2 = components[component_index_2]

            if component_1 is component_2:
                continue

            if min(len(component_1), len(component_2)) < min_size:
                merge_components(
                    components,
                    component_index_1,
                    component_index_2,
                    ind=max(component_1.ind, component_2.ind, edge_weight),
                )

    return components
