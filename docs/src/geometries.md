# Geometries, Weights and Absorption

RadonKA.jl offers four geometries:

|                | circle within a quadratic image | full image of any size           |
|----------------|---------------------------------|----------------------------------|
| parallel rays  | [`RadonParallelCircle`](@ref)   | [`RadonParallelRectangle`](@ref) |
| arbitrary rays | [`RadonFlexibleCircle`](@ref)   | [`RadonFlexibleRectangle`](@ref) |

`RadonParallelCircle` is the default. All geometries work with 2D and 3D arrays, on CPUs and GPUs, and with `radon`, `backproject`,
`backproject_filtered`, weights, absorption and automatic differentiation.

The following examples backproject some rays from the angle 0, so the images show the path of the rays.
There is also a [Pluto notebook](https://github.com/roflmaostc/RadonKA.jl/tree/main/examples/1_documentation_different_geometries.jl).

```julia
using RadonKA, ImageShow, ImageIO

angles = [0]

# size of the image
N = 200

sinogram = zeros((N - 1, length(angles)))
sinogram[1:5:end] .= 1
```

## `RadonParallelCircle`
The rays are parallel, and only the part of the image within a circle is considered.
The range or vector specifies the positions of the rays with respect to the center pixel `N ÷ 2 + 1`.

```julia
geometry = RadonParallelCircle(N, -(N-1)÷2:(N-1)÷2)

projection = backproject(sinogram, angles; geometry)

simshow(projection)
```
![](assets/parallel_geometry.png)

The detector can be smaller than the image:
```julia
sinogram_small = zeros((99, length(angles)))
sinogram_small[1:3:end] .= 1

geometry_small = RadonParallelCircle(N, -49:49)

projection_small = backproject(sinogram_small, angles; geometry=geometry_small)

simshow(projection_small)
```
![](assets/parallel_geometry_small.png)


## `RadonFlexibleCircle`
Each ray is specified by two points on the circle.
The first range indicates the positions where the rays enter the circle, the second one where they leave it.

```julia
geometry_fan = RadonFlexibleCircle(N, -(N-1)÷2:(N-1)÷2, range(-(N-1)÷4, (N-1)÷4, N-1))

projection_fan = backproject(sinogram, angles; geometry=geometry_fan)

simshow(projection_fan, γ=0.01)
```
![](assets/parallel_geometry_cone.png)

All rays can also meet in one point:
```julia
geometry_extreme = RadonFlexibleCircle(N, -(N-1)÷2:(N-1)÷2, zeros(N-1))

projection_extreme = backproject(sinogram, angles; geometry=geometry_extreme)

simshow(projection_extreme, γ=0.01)
```
![](assets/parallel_geometry_extreme.png)


## `RadonParallelRectangle`
The rays are parallel and pass the full image, which can have any size.

```julia
sinogram_rectangle = zeros(300, 1)
sinogram_rectangle[1:10:end] .= 1

geometry_rectangle = RadonParallelRectangle((200, 300), -150:149)

projection_rectangle = backproject(sinogram_rectangle, [π / 6]; geometry=geometry_rectangle)

simshow(projection_rectangle)
```
![](assets/rectangle_parallel.png)

Without specifying the positions, `RadonParallelRectangle((200, 300))` has enough rays to cover the full diagonal of the image.

The keyword `center` moves the center of rotation. Here, three angles are shown:
```julia
geometry_center = RadonParallelRectangle((200, 300), -50:10:50, center=(50, 100))

projection_center = backproject(ones(11, 3), [0, π / 4, π / 2]; geometry=geometry_center)

simshow(projection_center)
```
![](assets/rectangle_center.png)


## `RadonFlexibleRectangle`
Each ray is specified by two points on two parallel lines, one in front of the image and one behind it.
`distance` contains the distances of both lines to the center of rotation.

For example, a fan beam with a point source and a flat detector:
```julia
source = zeros(31)
detector = -300:20:300

geometry_source = RadonFlexibleRectangle((200, 300), source, detector, distance=(150, 150))

projection_source = backproject(ones(31, 1), angles; geometry=geometry_source)

simshow(projection_source)
```
![](assets/rectangle_fan.png)


## Weights
If some rays are stronger than others, each geometry accepts an array with weights as the last argument.

```julia
geometry_weight = RadonParallelCircle(N, -(N-1)÷2:(N-1)÷2, abs.(-(N-1)÷2:(N-1)÷2))

projection_weight = backproject(sinogram, angles; geometry=geometry_weight)

simshow(projection_weight)
```
![](assets/weights.png)


## Absorption
The rays are attenuated with `exp(-μ * x)`, where `x` is the distance to the point where the ray enters the circle or the rectangle. 
`μ` is in units of 1 / pixel.

```julia
projection_exp = backproject(sinogram, angles; geometry=geometry_extreme, μ=0.04)

simshow(projection_exp)
```
![](assets/parallel_geometry_mu.png)


### Spatially Varying Absorption
If the absorption depends on the position, `μ` is an array with the same size as the image.

```julia
using IndexFunArrays

μ = 0.5 .* box((N, N), (2, 50))

simshow(μ)
```
![](assets/mu_spatially.png)

```julia
projection_1 = backproject(sinogram, angles; μ)
projection_2 = backproject(sinogram, angles .+ π / 4; μ)

[simshow(projection_1) simshow(projection_2)]
```
![](assets/mu_spatially_backprojected.png)
