# Quick start
This page shows the most important functions within a few minutes. Everything runs on a CPU, a GPU is optional.

## Installation
Julia 1.10 or newer is required. The other packages are only used to load and show images:
```julia
julia> ]add RadonKA ImageShow ImageIO TestImages
```

## Radon transform
[`radon`](@ref) sums up the values of an image along parallel rays, for each angle (in radians). We use a common test image:

```@example quickstart
using RadonKA, ImageShow, ImageIO, TestImages

img = Float32.(TestImages.shepp_logan(256))

simshow(img)
```

The result is called *sinogram*. Each column is the projection for one angle:

```@example quickstart
angles = range(0f0, 2f0π, 361)[1:360]

sinogram = radon(img, angles)

simshow(sinogram)
```

```@example quickstart
size(img), size(sinogram)
```

!!! note "Why 255 and not 256?"
    The center of rotation is always a pixel, `256 ÷ 2 + 1 = 129`, and the rays have a distance of 1 pixel. There are 127 rays on each side of the center which stay
    within the image, so the size of a sinogram is odd by default.

## Backprojection
[`backproject`](@ref) is the adjoint operation, it smears the sinogram back into the image. This is not the inverse, so the result is blurry. 
[`backproject_filtered`](@ref) filters the sinogram before, and reconstructs the image except for a constant factor:

```@example quickstart
img_backproject = backproject(sinogram, angles)

img_filtered = backproject_filtered(sinogram, angles)

# negative values are artifacts
[simshow(img_backproject) simshow(max.(0, img_filtered))]
```

!!! note "Images with an odd size"
    `backproject` can't know the size of the original image and assumes an even one. For an image of size `(255, 255)`, specify it with 
    `geometry=RadonParallelCircle(255, -127:127)`. See [Odd sized arrays](tutorial.md#Odd-sized-arrays).

## The full image
By default, the image has to be quadratic and everything outside of the largest circle is ignored.
If there is something in the corners, or if the image is not quadratic, use [`RadonParallelRectangle`](@ref):

```@example quickstart
img_full = img[40:220, :] .+ 0.2f0

geometry = RadonParallelRectangle(size(img_full))

sinogram_full = radon(img_full, angles; geometry)

reconstruction = backproject_filtered(sinogram_full, angles; geometry)

[simshow(img_full) simshow(max.(0, reconstruction))]
```

## Fan beam
All geometries work with the same functions. For a fan beam, all rays start at the same point and end on a detector.
[`RadonFlexibleRectangle`](@ref) needs both positions for each ray:

```@example quickstart
# 13 rays, the source and the detector have a distance of 256 pixels to the center
geometry = RadonFlexibleRectangle((256, 256), zeros(13), -240:40:240, distance=256)

# the path of the rays for one angle, and for three angles
rays_1 = backproject(ones(Float32, 13, 1), [0f0]; geometry)
rays_3 = backproject(ones(Float32, 13, 3), [0f0, 2f0π / 3, 4f0π / 3]; geometry)

[simshow(rays_1) simshow(rays_3)]
```

## Cone beam
3D arrays are processed slice by slice, which is much faster than a loop. The size of a sinogram is `(rays, angles, slices)`.

The rays of a [`RadonFlexibleCone`](@ref) can also pass several slices. The start and the end points have two coordinates, one within the slice and one along the 
rotational axis:

```@example quickstart
# a hollow ball next to a box
ball = [20 < hypot(i - 40, j - 30, k - 32) < 26 for i in 1:80, j in 1:80, k in 1:64]
box = [abs(i - 40) < 14 && abs(j - 66) < 8 && abs(k - 32) < 20 for i in 1:80, j in 1:80, k in 1:64]
volume = Float32.(ball .+ box)

# a point source and a detector with 200 × 160 pixels
geometry = RadonFlexibleCone(size(volume), (0, 0), (-100:99, (-80:79)'), distance=(200, 200))

sinogram = radon(volume, Float32[0, π / 4, π / 2]; geometry)

# the projection on the detector for each angle
[simshow(sinogram[:, 1, :]) simshow(sinogram[:, 2, :]) simshow(sinogram[:, 3, :])]
```
See [Geometries, Weights and Absorption](geometries.md) for all options, and for rays which are attenuated.

## GPU
Move the array to the GPU, the rest stays the same. For NVIDIA GPUs, install [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl):
```julia
using CUDA

img_c = CuArray(img)

sinogram_c = radon(img_c, angles)
backproject_c = backproject(sinogram_c, angles)

# copy it back to the CPU
Array(backproject_c)
```
Use `Float32`, it is much faster than `Float64` on most GPUs. The first call takes a few seconds because the code is compiled.

For a fast calculation on the CPU, start Julia with several threads: `julia --threads=auto`.

## Next steps
* [Tutorial](tutorial.md): 3D arrays, in-place versions, own filters and automatic differentiation
* [Geometries, Weights and Absorption](geometries.md): all geometries with images
* [Notebooks](notebooks.md): interactive examples, e.g. an iterative reconstruction and 3D printing
* [Benchmark](benchmark.md): comparison with other libraries, and tips for the performance
* [Function Docstrings](functions.md)
