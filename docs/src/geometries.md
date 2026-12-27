# Geometries, Weights and Absorption

A geometry defines the path of the rays. These images show some rays for a single angle:

![Path of the rays for all geometries](assets/notebook_geometries.png)

| Geometry | Rays | Image | Typical example |
|:---|:---|:---|:---|
| [`RadonParallelCircle`](@ref) | parallel | circle within a quadratic image | parallel beam, this is the default |
| [`RadonFlexibleCircle`](@ref) | arbitrary | circle within a quadratic image | rays which are [refracted at a vial](#Refraction-at-a-glass-vial) |
| [`RadonParallelRectangle`](@ref) | parallel | full image of any size | parallel beam, if the corners of the image matter |
| [`RadonFlexibleRectangle`](@ref) | arbitrary | full image of any size | fan beam with a point source and a detector |
| [`RadonFlexibleCone`](@ref) | arbitrary, in 3D | full volume of any size | cone beam with a point source and a detector |

With the first four geometries, each ray stays within a slice of a 3D array. All slices are independent of each other.
With `RadonFlexibleCone`, the rays can pass several slices.

All geometries work on CPUs and GPUs, and with `radon`, `backproject`, `backproject_filtered`, [weights](#Weights), [absorption](#Absorption) and automatic differentiation.

!!! tip
    If the rays are parallel and equally spaced, use one of the parallel geometries with a range for the positions. This is the fastest method, see the [benchmark](benchmark.md).

The following examples backproject some rays from the angle 0, so the images show the path of the rays.
You can also change them in a [Pluto notebook](notebooks.md#Geometries,-weights-and-absorption).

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


### Refraction at a glass vial
In tomographic volumetric printing, the resin is in a cylindrical glass vial which refracts the rays.
The circle is the resin, so only the positions where a ray enters and leaves the resin are required:
```julia
# radius of the resin (the radius of the circle) and of the vial in pixels
R = (N - 1) ÷ 2
R_vial = 1.05 * R

# a ray with the distance `h` to the center, which is refracted at both surfaces of the glass
function refract(h; n_glass=1.5, n_resin=1.48)
    # change of the direction
    δ = asin(h / R_vial) - asin(h / R_vial / n_glass) + asin(h / R / n_glass) - asin(h / R / n_resin)
    # distance of the refracted ray to the center, and half of its length within the resin
    b = h / n_resin
    c = sqrt(R^2 - b^2)
    return b * cos(δ) + c * sin(δ), b * cos(δ) - c * sin(δ)
end

rays = refract.(range(-R_vial, R_vial, 31))
geometry_vial = RadonFlexibleCircle(N, first.(rays), last.(rays))

projection_vial = backproject(ones(31, 1), angles; geometry=geometry_vial)

simshow(projection_vial)
```
![](assets/vial.png)

The rays cross each other, but this does not affect the performance.
For a real print, use about one ray per pixel (or more if only a few angles are used) and the absorption `μ` of the resin, see [below](#Absorption).
The absorbed dose is `μ .* backproject(patterns, angles; geometry, μ)`.
There is a [Pluto notebook](notebooks.md#Tomographic-Volumetric-Additive-Manufacturing) which optimizes the patterns.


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


## `RadonFlexibleCone`
Each ray is specified by two points on two parallel planes, one in front of the volume and one behind it.
A point has two coordinates: the `height` as for the other geometries, and `z` along the rotational axis.

For example, a cone beam with a point source and a flat detector:
```julia
source = (0, 0)
# 13 × 7 pixels: the height is a vector, and z a row vector
detector = (-150:25:150, (-60:20:60)')

geometry_cone = RadonFlexibleCone((200, 200, 100), source, detector, distance=(200, 150))

# the size of a sinogram is (height, angles, z)
projection_cone = backproject(ones(13, 1, 7), angles; geometry=geometry_cone)

# a slice perpendicular to the rotational axis, and one which contains the axis
[simshow(projection_cone[:, :, 51]) simshow(ones(200, 5)) simshow(projection_cone[:, 101, :])]
```
![](assets/cone.png)

The source and the detector can be shifted or have any distance. With matrices of the size of the detector instead of vectors, 
each ray can have arbitrary start and end points:
```julia
geometry_random = RadonFlexibleCone((200, 200, 100), (100 .* randn(13, 7), 50 .* randn(13, 7)), (100 .* randn(13, 7), 50 .* randn(13, 7)))
```
On a GPU, the backprojection of a regular detector is much faster than the one of arbitrary rays, see the [benchmark](benchmark.md#GPU,-cone-beam).


## Weights
If some rays are stronger than others, each geometry accepts an array with weights as the last argument.

```julia
geometry_weight = RadonParallelCircle(N, -(N-1)÷2:(N-1)÷2, abs.(-(N-1)÷2:(N-1)÷2))

projection_weight = backproject(sinogram, angles; geometry=geometry_weight)

simshow(projection_weight)
```
![](assets/weights.png)


## Absorption
The rays are attenuated with `exp(-μ * x)`, where `x` is the distance to the point where the ray enters the circle, the rectangle or the volume.
`μ` is in units of 1 / pixel.
Within a pixel, the attenuation is evaluated at the point where the ray leaves it. So for a constant `μ`, the result is smaller than
the exact integral by a factor of about `1 - μ / 2`, for example 0.5 % for `μ=0.01`.

```julia
projection_exp = backproject(sinogram, angles; geometry=geometry_extreme, μ=0.04)

simshow(projection_exp)
```
![](assets/parallel_geometry_mu.png)


### Spatially Varying Absorption
If the absorption depends on the position, `μ` is an array with the same size as the image.

```julia
# a small box in the center
μ = zeros(N, N)
μ[100:101, 76:125] .= 0.5

simshow(μ)
```
![](assets/mu_spatially.png)

```julia
projection_1 = backproject(sinogram, angles; μ)
projection_2 = backproject(sinogram, angles .+ π / 4; μ)

[simshow(projection_1) simshow(projection_2)]
```
![](assets/mu_spatially_backprojected.png)
