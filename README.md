# neuron-image-analysis
Tools to analyze features of neurons and cells from microscopy images.

This computational tool automates the process of neuron structural analysis for fluorescence microscopy images, using contour detection and skeletonization to find cell body centers and quantify structural information on neurites and branch structures.

Tested and supported file types include .jpg, .png, .tif, and .jfif; should also work with .jpeg, .tiff, and .bmp

Key parameters:
- Number of branches
- Number of branch points and endpoints
- Neurite branch lengths (including longest for each center node and total)
- Number of nodes per branch
- Euclidean distance from center nodes to endpoints

Considerations:
- Image magnifications currently assume dimensions of 1540px x 1540px
- Pixel-to-micron conversions are set at 0.611μm x 0.611μm

Code written by Linden Faye, working with Timothy Morgan, Amanda Loke, and Eric H Chang at the Feinstein Institutes for Medical Research in New York, USA.
