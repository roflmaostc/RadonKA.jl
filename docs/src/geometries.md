# Specify Different Geometries and Absorption
RadonKA.jl offers four different geometries right now:

|               | circle within a quadratic image  | full rectangular image           |
|---------------|----------------------------------|----------------------------------|
| parallel rays | [`RadonParallelCircle`](@ref)    | [`RadonParallelRectangle`](@ref) |
| arbitrary rays| [`RadonFlexibleCircle`](@ref)    | [`RadonFlexibleRectangle`](@ref) |

All of them work with 2D and 3D arrays, `radon`, `backproject`, `backproject_filtered`, weights, absorption, automatic differentiation and on GPUs.
See also this [pluto notebook](https://github.com/roflmaostc/RadonKA.jl/tree/main/examples/documentation_different_geometries.jl)

The simple and default interface is `RadonParallelCircle`. This traces the rays parallel through the volume.
However, only rays inside a circle of the image are considered.

## RadonParallelCircle
See also the [`RadonParallelCircle`](@ref) docstring.
The essence is the specification of a range or vector where the incoming position of a ray is.
This is with respect to the center pixel at `div(N, 2) +1`.

### Parallel
The first example is the default. Just a parallel ray geometry.
```julia
angles = [0]

# output image size
N = 200

sinogram = zeros((N - 1, length(angles)))
sinogram[1:5:end] .= 1

geometry_parallel = RadonParallelCircle(N, -(N-1)÷2:(N-1)÷2)

projection_parallel = backproject(sinogram, angles; geometry=geometry_parallel);

simshow(projection_parallel)
```
![](../assets/parallel_geometry.png)

### Parallel Small

```julia
sinogram_small = zeros((99, length(angles)))
sinogram_small[1:3:end] .= 1

geometry_small = RadonParallelCircle(200, -49:49)

projection_small = backproject(sinogram_small, angles; geometry=geometry_small);

simshow(projection_small)
```
![](../assets/parallel_geometry_small.png)


## `RadonFlexibleCircle`
See also the [`RadonFlexibleCircle`](@ref) docstring.
This interface has a simple API but is quite powerful.
The first range indicates the position upon entrance in the circle.
The second range indicates the position upon exit of the circle.

### fan Beam
```julia
geometry_fan = RadonFlexibleCircle(N, -(N-1)÷2:(N-1)÷2, range(-(N-1)÷4, (N-1)÷4, N-1))

projected_fan = backproject(sinogram, angles; geometry=geometry_fan);

simshow(projected_fan, γ=0.01)
```
![](../assets/parallel_geometry_cone.png)

```julia
geometry_extreme = RadonFlexibleCircle(N, -(N-1)÷2:(N-1)÷2, zeros((199,)))

projected_extreme = backproject(sinogram, angles; geometry=geometry_extreme);

simshow(projected_extreme, γ=0.01)
```
![](../assets/parallel_geometry_extreme.png)

## `RadonParallelRectangle`
See also the [`RadonParallelRectangle`](@ref) docstring.
The rays pass the full image, so nothing is cut off by a circle and the image can have any size.
Per default, there are enough rays to cover the full diagonal of the image.

```julia
img = rand(Float32, 200, 300)
angles = range(0f0, 1f0π, 401)[1:end-1]

geometry = RadonParallelRectangle(size(img))

# size (363, 400)
sinogram = radon(img, angles; geometry)
# size (200, 300)
img_backprojected = backproject(sinogram, angles; geometry)
```

The positions of the rays, their weights and the center of rotation can be specified.
There are no limits for the positions, rays which do not hit the image are 0.

```julia
# 801 rays with a distance of 0.5 pixels, the rotation axis is not in the center of the image
geometry = RadonParallelRectangle((200, 300), -200:0.5:200, center=(90.5, 151))
```

A quadratic image does not need the tuple, `RadonParallelRectangle(200)` is the same as `RadonParallelRectangle((200, 200))`.

## `RadonFlexibleRectangle`
See also the [`RadonFlexibleRectangle`](@ref) docstring.
Each ray is specified by two points. They are located on two parallel lines on opposite sides of the center of rotation.
The keyword `distance` is the distance of the lines to the center of rotation.

### Fan Beam Tomography
A point source with a distance of 500 pixels to the center of rotation, and a flat detector with 601 pixels at a distance of 300 pixels:
```julia
geometry = RadonFlexibleRectangle((200, 300), zeros(601), -300:300, distance=(500, 300))
sinogram = radon(img, angles; geometry)
```

# Using Different weighting
For example, if in your application some rays are stronger than others you can include weight factor array into the API.

```julia
geometry_weight = RadonParallelCircle(N, -(N-1)÷2:(N-1)÷2, abs.(-(N-1)÷2:(N-1)÷2))
projection_weight = backproject(sinogram, angles; geometry=geometry_weight);

simshow(projection_weight)
```
![](../assets/weights.png)

### Absorption

The ray gets some attenuation with `exp(-μ*x)` where `x` is the distance traveled to the entry point of the circle. `μ` is in units of pixel.
For the rectangular geometries, `x` is the distance to the edge of the image. Therefore, the attenuation of the same point depends on the 
shape of the image. If the absorbing medium does not fill the full image, use an array for `μ` as described below.

```julia
projected_exp = backproject(sinogram, angles; geometry=geometry_extreme, μ=0.04);

simshow(projected_exp)
```
![](../assets/parallel_geometry_mu.png)


### Spatially Varying Absorption

The ray gets some attenuation with `exp(-μ*x)` where `μ` varies spatially.
To represent this spatial variation, we can simply use an array for μ.

```julia
μ = 0.5 .* box((N, N), (2, 50));

simshow(μ)
```
![](../assets/mu_spatially.png)


```julia
projected_1 = backproject(sinogram, angles, μ=μ);
projected_2 = backproject(sinogram, angles .+ π / 4, μ=μ);

[simshow(projected_1) simshow(projected_2)]
```
![](../assets/mu_spatially_backprojected.png)
