# Tutorial

There are several notebooks with examples on [GitHub](https://github.com/roflmaostc/RadonKA.jl/tree/main/examples). 
To run them, clone the repository, start Julia in the folder `examples` and do:
```julia
julia> using Pkg; Pkg.activate("."); Pkg.instantiate()

julia> using Pluto; Pluto.run()
```

The times below were measured with an AMD Ryzen 9 5900X (24 threads) and a NVIDIA GeForce RTX 3060. The first call takes longer because of the compilation.

## Radon transform
The Radon transform only requires an image and some angles:
```julia
using RadonKA, ImageShow, ImageIO, TestImages

img = Float32.(testimage("resolution_test_512"))

angles = range(0f0, 2f0π, 500)[begin:end-1]

# 0.015644 seconds
@time sinogram = radon(img, angles);

# in Pluto or Jupyter
simshow(sinogram)
```
![](assets/sinogram.png)

## Backprojection (adjoint Radon transform)
```julia
# 0.017394 seconds
@time img_backproject = backproject(sinogram, angles);

[simshow(img) simshow(img_backproject)]
```
Left is the original image and right the simple backprojection.
![](assets/sample_backproject.png)

## Filtered backprojection
In the absence of noise, the filtered backprojection works well:
```julia
# 0.027191 seconds
@time img_filtered = backproject_filtered(sinogram, angles);

simshow(img_filtered)
```
![](assets/filtered.png)

## Rectangular images
By default, the image has to be quadratic and only the part within a circle is considered. 
With [`RadonParallelRectangle`](@ref) the full image is used, and it can have any size:
```julia
img_rectangle = img[1:350, :]

geometry = RadonParallelRectangle(size(img_rectangle))

sinogram_rectangle = radon(img_rectangle, angles; geometry)
img_rectangle_filtered = backproject_filtered(sinogram_rectangle, angles; geometry)

[simshow(img_rectangle) simshow(img_rectangle_filtered)]
```
![](assets/rectangle_filtered.png)

See [Geometries, Weights and Absorption](geometries.md) for fan beams, absorption and more.

## 3D arrays
The transform is calculated along the first and second dimension, the third dimension is just a *batch* dimension.
This is much faster than a loop over the slices.
```julia
volume = randn(Float32, (512, 512, 512))

# 0.994501 seconds
@time radon(volume, angles);
```

## CUDA
Arrays on a GPU work the same way. The element type should be `Float32` for a good performance.
```julia
using CUDA

img_c = CuArray(img)

# 0.000620 seconds
CUDA.@time sinogram_c = radon(img_c, angles);

volume_c = CuArray(volume)

# 0.146980 seconds
CUDA.@time radon(volume_c, angles);
```

## Odd sized arrays
The size of a sinogram is odd for even and for odd sized images. Therefore, `backproject` does not know the size of the original image, 
and returns an even sized array per default. Specify the geometry to get an odd size:
```julia
julia> x = randn((5, 5));

julia> y = radon(x, range(0, 2π, 5));

julia> size(backproject(y, range(0, 2π, 5)))
(6, 6)

julia> size(backproject(y, range(0, 2π, 5), geometry=RadonParallelCircle(5, -2:2)))
(5, 5)
```
