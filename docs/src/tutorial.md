# Tutorial
This page explains the features step by step. If you are new, start with the [Quick start](quickstart.md). 
The [Notebooks](notebooks.md) contain most of the examples in an interactive form.

The times below were measured with an AMD Ryzen 9 5900X (24 threads) and a NVIDIA GeForce RTX 3060. The first call takes longer because of the compilation.

## Radon transform and backprojection
The Radon transform only requires an image and some angles, and `backproject` is its adjoint:
```julia
using RadonKA, ImageShow, ImageIO, TestImages

img = Float32.(testimage("resolution_test_512"))

angles = range(0f0, 2f0π, 500)[begin:end-1]

# 0.015926 seconds
@time sinogram = radon(img, angles);

# 0.017100 seconds
@time img_backproject = backproject(sinogram, angles);

# in Pluto or Jupyter
simshow(sinogram)
```
![](assets/sinogram.png)

```julia
[simshow(img) simshow(img_backproject)]
```
Left is the original image and right the simple backprojection.
![](assets/sample_backproject.png)

## Filtered backprojection
In the absence of noise, the filtered backprojection works well:
```julia
# 0.022454 seconds
@time img_filtered = backproject_filtered(sinogram, angles);

simshow(img_filtered)
```
![](assets/filtered.png)

The default is a ramp filter, which amplifies noise. The keyword `filter` accepts any other filter in Fourier space, with the zero frequency at the 
index `n ÷ 2 + 1`. For example, a ramp multiplied with a Hann window suppresses the high frequencies:
```@example filter
using RadonKA, ImageShow, ImageIO, TestImages

phantom = Float32.(TestImages.shepp_logan(256))
angles = range(0f0, 2f0π, 361)[1:360]
sinogram = radon(phantom, angles)
noisy = sinogram .+ 2 .* randn(Float32, size(sinogram))

n = size(sinogram, 1)
k = (1:n) .- (n ÷ 2 + 1)
hann = Float32.(abs.(k) .* (1 .+ cospi.(2 .* k ./ n)) ./ 2)

ramp_filtered = backproject_filtered(noisy, angles)
hann_filtered = backproject_filtered(noisy, angles; filter=hann)

[simshow(max.(0, ramp_filtered)) simshow(max.(0, hann_filtered))]
```
Left is the ramp filter and right the Hann window.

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
So a sinogram has the size `(rays, angles, slices)`. This is much faster than a loop over the slices.
Only the rays of a [`RadonFlexibleCone`](@ref) can pass several slices.
```julia
volume = randn(Float32, (512, 512, 512))

# 0.886492 seconds
@time radon(volume, angles);
```

## CUDA
Arrays on a GPU work the same way. The element type should be `Float32` for a good performance.
```julia
using CUDA

img_c = CuArray(img)

# 0.000568 seconds
CUDA.@time sinogram_c = radon(img_c, angles);

volume_c = CuArray(volume)

# 0.136271 seconds
CUDA.@time radon(volume_c, angles);
```

## In-place versions
[`radon!`](@ref) and [`backproject!`](@ref) store the result in an existing array:
```julia
sinogram_c = similar(volume_c, (511, length(angles), size(volume_c, 3)))

radon!(sinogram_c, volume_c, angles)
backproject!(volume_c, sinogram_c, angles)
```
They are as fast as `radon` and `backproject` on a GPU and slightly faster on a CPU. The main advantage is the memory: on the GPU,
this example allocates only 12 MiB for the Radon transform, instead of 510 MiB.

The slices are independent (except for [`RadonFlexibleCone`](@ref)), so a volume which is larger than the memory of the GPU can be split into several parts:
```julia
sinogram_volume = zeros(Float32, 511, length(angles), size(volume, 3))

for z in Iterators.partition(axes(volume, 3), 128)
    sinogram_volume[:, :, z] = Array(radon(CuArray(volume[:, :, z]), angles))
end
```

## Automatic differentiation
`radon`, `backproject` and `backproject_filtered` can be differentiated with respect to the array.
Any package can be used via [DifferentiationInterface.jl](https://github.com/JuliaDiff/DifferentiationInterface.jl), for example to reconstruct an image with gradient descent:
```julia
using DifferentiationInterface
import Zygote

loss(x, sinogram, angles) = sum(abs2, radon(x, angles) .- sinogram)

function reconstruct(sinogram, angles; iterations=100, step=2f-6)
    x = zero(backproject(sinogram, angles))
    for _ in 1:iterations
        x .-= step .* gradient(loss, AutoZygote(), x, Constant(sinogram), Constant(angles))
    end
    return x
end

simshow(reconstruct(sinogram, angles))
```
![](assets/gradient_descent.png)

A gradient takes as long as one `radon` and one `backproject`. These packages are tested:

| Package | CPU | GPU |
|:---|:---|:---|
| Zygote.jl (and others based on ChainRulesCore.jl) | ✓ | ✓ |
| Mooncake.jl | ✓ | ✓ |
| Enzyme.jl | ✓ | only the transforms, but not the broadcasting of the loss |
| ForwardDiff.jl | ✓ | only `pushforward` |
| ReverseDiff.jl | ✓ | - |

Enzyme.jl requires `AutoEnzyme(function_annotation=Enzyme.Const)` if the function captures other arrays.

!!! warning
    Derivatives with respect to the angles, the geometry and `μ` are not implemented. Depending on the package, they are an error, `nothing` or `NaN`.

## Odd sized arrays
By default, the size of a sinogram is odd for even and for odd sized images. Therefore, `backproject` does not know the size of the original image, 
and returns an even sized array per default. Specify the geometry to get an odd size:
```julia
julia> x = randn((5, 5));

julia> y = radon(x, range(0, 2π, 5));

julia> size(backproject(y, range(0, 2π, 5)))
(6, 6)

julia> size(backproject(y, range(0, 2π, 5), geometry=RadonParallelCircle(5, -2:2)))
(5, 5)
```
[`backproject!`](@ref) knows the size of the image, so this isn't required there.
