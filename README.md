# EGBIS
A simple python package for segmentation.

# How to use?
Here is a snippet for usage:
```py
from egbis.segment import segment
import cv2

segmentation = segment(
    cv2.imread("example.png"),
    directions=[(0, 1), (1, 0)],
    k=100,
    sigma=0.8,
    min_size=50,
)
```

- `k`: the higher it is, the bigger the regions.
- `sigma`: how strongly the image is smoothed before the segmentation. By default, it is 0 and the image is not smoothed.
- `min_size`: regions with fewer pixels are joined to a neighbour. By default, it is 0 and all regions are kept.

In the end you'll receive something like:

![First example](example/example_2.png)

![Second example](example/example_1.png)

![Third example](example/example_3.png)

# Citations
```
Felzenszwalb, P.F., Huttenlocher, D.P. Efficient Graph-Based Image Segmentation. International Journal of Computer Vision 59, 167–181 (2004). https://doi.org/10.1023/B:VISI.0000022288.19776.77
```
