export RadonGeometry, RadonParallelCircle, RadonFlexibleCircle, RadonParallelRectangle, RadonFlexibleRectangle, RadonFlexibleCone

"""
    abstract type RadonGeometry end

Abstract supertype for all geometries which are supported by `radon` and `backproject`.

List of geometries:
* [`RadonParallelCircle`](@ref)
* [`RadonFlexibleCircle`](@ref)
* [`RadonParallelRectangle`](@ref)
* [`RadonFlexibleRectangle`](@ref)
* [`RadonFlexibleCone`](@ref)

The circles only consider the part of a quadratic image within the largest circle around the center.
The rectangles consider all pixels of an image with an arbitrary size.
For all of them, the rays are perpendicular to the rotational axis, so each slice of a 3D array is independent. 
The rays of a cone pass several slices.

See [`radon`](@ref) and [`backproject`](@ref) how to apply.
"""
abstract type RadonGeometry end

"""
    RadonParallelCircle(N, in_height, weights)

- `N` is the size of the first and second dimension of the input array for `radon`.

- `in_height` is a vector or a range indicating the positions of the detector with respect to the midpoint which is located at `N ÷ 2 + 1`. The rays travel along straight parallel paths through the array. Maximum and minimum values are `(N+1) ÷ 2 - 1` and `-(N+1) ÷ 2 + 1` respectively.

For example, for an array of size `N=10` the default definition is: `RadonParallelCircle(10, -4:4)`
So the resulting sinogram has the shape: `(9, length(angles), size(array, 3))`.

- `weights` can weight each of the rays with different strength. Per default `weights = 0 .* in_height .+ 1`

See [`radon`](@ref) and [`backproject`](@ref) how to apply.
"""
struct RadonParallelCircle{T, T2} <: RadonGeometry
    N::Int
    in_height::T
    weights::T2

    function RadonParallelCircle(N, in_height)
        @assert minimum(in_height) >= -(N+1) ÷ 2 + 1 && maximum(in_height) <= (N+1) ÷ 2 - 1 "The in_height values are out of bounds. Limits are: $(-(N+1) ÷ 2 + 1) and $((N+1) ÷ 2 - 1)"
        weights = in_height .* 0 .+ 1
        return new{typeof(in_height), typeof(weights)}(N, in_height, weights) 
    end

    function RadonParallelCircle(N, in_height, weights)
        @assert minimum(in_height) >= -(N+1) ÷ 2 + 1 && maximum(in_height) <= (N+1) ÷ 2 - 1 "The in_height values are out of bounds. Limits are: $(-(N+1) ÷ 2 + 1) and $((N+1) ÷ 2 - 1)"
        return new{typeof(in_height),typeof(weights)}(N, in_height, weights) 
    end
end


"""
    RadonFlexibleCircle(N, in_height, out_height, weights)

- `N` is the size of the first and second dimension of the input for `radon`.
- `in_height` is a vector or range indicating the vertical positions of the rays entering the circle with respect to the midpoint which is located at `N ÷ 2 + 1`. Maximum and minimum values are `(N+1) ÷ 2 - 1` and `-(N+1) ÷ 2 + 1` respectively.
- `out_height` is a vector or range indicating the vertical positions of the rays exiting the circle with respect to the midpoint which is located at `N ÷ 2 + 1`. Maximum and minimum values are `(N+1) ÷ 2 - 1` and `-(N+1) ÷ 2 + 1` respectively.


One definition could be: `RadonFlexibleCircle(10, -4:4, zeros((9,)))`
It would describe rays which enter the circle at positions `-4:4` but all of them would focus at the position 0 when leaving the circle.
This is an extreme form of fan beam tomography.

- `weights` can weight each of the rays with different strength. Per default `weights = 0 .* in_height .+ 1`

See [`radon`](@ref) and [`backproject`](@ref) how to apply.
"""
struct RadonFlexibleCircle{T, T2, T3} <: RadonGeometry
    N::Int
    in_height::T
    out_height::T2
    weights::T3
    function RadonFlexibleCircle(N, in_height, out_height)
        @assert minimum(in_height) >= -(N+1) ÷ 2 + 1 && maximum(in_height) <= (N+1) ÷ 2 - 1 "The in_height values are out of bounds. Limits are: $(-(N+1) ÷ 2 + 1) and $((N+1) ÷ 2 - 1)"
        @assert minimum(out_height) >= -(N+1) ÷ 2 + 1 && maximum(out_height) <= (N+1) ÷ 2 - 1 "The out_height values are out of bounds. Limits are: $(-(N+1) ÷ 2 + 1) and $((N+1) ÷ 2 - 1)"
        weights = in_height .* 0 .+ 1 
        return new{typeof(in_height), typeof(out_height), typeof(weights)}(N, in_height, out_height, weights) 
    end

    function RadonFlexibleCircle(N, in_height, out_height, weights)
        @assert minimum(in_height) >= -(N+1) ÷ 2 + 1 && maximum(in_height) <= (N+1) ÷ 2 - 1 "The in_height values are out of bounds. Limits are: $(-(N+1) ÷ 2 + 1) and $((N+1) ÷ 2 - 1)"
        @assert minimum(out_height) >= -(N+1) ÷ 2 + 1 && maximum(out_height) <= (N+1) ÷ 2 - 1 "The out_height values are out of bounds. Limits are: $(-(N+1) ÷ 2 + 1) and $((N+1) ÷ 2 - 1)"
        return new{typeof(in_height), typeof(out_height), typeof(weights)}(N, in_height, out_height, weights) 
    end
end


# center of rotation, always a pixel
_default_center(size) = size .÷ 2 .+ 1
# distance of the center of rotation to the furthest corner
function _corner_distance(size, center)
    lo, hi = center .- 0.5, size .+ 0.5 .- center
    return hypot(max.(abs.(lo), abs.(hi))...)
end

function _default_height(size, center)
    r = ceil(Int, _corner_distance(size, center))
    return -r:r
end

function _check_rectangle(size, weights, heights...)
    all(>(0), size) || throw(ArgumentError("the size of the image has to be positive, but is $size"))
    for x in heights
        length(x) == length(weights) || 
            throw(DimensionMismatch("heights and weights need to have the same length, but got $(length(x)) and $(length(weights))"))
    end
end

"""
    RadonParallelRectangle(size, in_height, weights; center)

Parallel rays through the full, rectangular image. In contrast to [`RadonParallelCircle`](@ref), the 
rays are not restricted to a circle and the image does not need to be quadratic. 

- `size` is a tuple with the size of the first and second dimension of the input array for `radon`. An integer `N` is equivalent to `(N, N)`.

- `in_height` is a vector or a range indicating the positions of the rays with respect to the center of rotation. There are no limits for the values,
  rays which don't hit the image are 0. Per default, the rays have a distance of 1 and cover the full diagonal of the image, so
  no part of the image is lost at any angle.

- `weights` can weight each of the rays with different strength. Per default `weights = 0 .* in_height .+ 1`

- `center` is the center of rotation in pixels. The values do not need to be integers. Per default `center = size .÷ 2 .+ 1`, as for the other geometries.

See [`radon`](@ref) and [`backproject`](@ref) how to apply.

# Example
```jldoctest
julia> array = ones((2, 4));

julia> geometry = RadonParallelRectangle((2, 4), -2:1);

julia> radon(array, [0, π/2]; geometry)
4×2 Matrix{Float64}:
 2.0  0.0
 2.0  0.0
 2.0  4.0
 2.0  4.0
```
"""
struct RadonParallelRectangle{T, T2} <: RadonGeometry
    size::NTuple{2, Int}
    in_height::T
    weights::T2
    center::NTuple{2, Float64}

    function RadonParallelRectangle(size::NTuple{2, Integer}, in_height, weights; center=_default_center(size))
        _check_rectangle(size, weights, in_height)
        return new{typeof(in_height), typeof(weights)}(size, in_height, weights, Tuple(center)) 
    end
end
RadonParallelRectangle(size::NTuple{2, Integer}, in_height; kwargs...) = 
    RadonParallelRectangle(size, in_height, in_height .* 0 .+ 1; kwargs...)
RadonParallelRectangle(size::NTuple{2, Integer}; center=_default_center(size)) = 
    RadonParallelRectangle(size, _default_height(size, center); center)
RadonParallelRectangle(N::Integer, args...; kwargs...) = RadonParallelRectangle((N, N), args...; kwargs...)


"""
    RadonFlexibleRectangle(size, in_height, out_height, weights; center, distance)

Arbitrary rays through the full, rectangular image, e.g. for fan beam tomography. 
In contrast to [`RadonFlexibleCircle`](@ref), the rays are not restricted to a circle and the image does not need to be quadratic.

Each ray is a straight line through two points. The first point is on the line which has the distance 
`distance[1]` to the center of rotation, on the side where the rays enter. 
The second one is on the line with the distance `distance[2]` on the opposite side.

- `size` is a tuple with the size of the first and second dimension of the input array for `radon`. An integer `N` is equivalent to `(N, N)`.
- `in_height` is a vector or range indicating the position of each ray on the first line, with respect to the center of rotation.
- `out_height` is a vector or range indicating the position of each ray on the second line.
- `weights` can weight each of the rays with different strength. Per default `weights = 0 .* in_height .+ 1`
- `center` is the center of rotation in pixels. The values do not need to be integers. Per default `center = size .÷ 2 .+ 1`
- `distance` is a tuple with both distances, or a single number if they are the same. The default is half of the diagonal of the image. 
  The full line through both points is considered, even if a point is within the image.

A flat detector and a point source, both with a distance of 1000 pixels to the center of rotation:
`RadonFlexibleRectangle((200, 300), zeros(801), -400:400, distance=1000)`

See [`radon`](@ref) and [`backproject`](@ref) how to apply.
"""
struct RadonFlexibleRectangle{T, T2, T3} <: RadonGeometry
    size::NTuple{2, Int}
    in_height::T
    out_height::T2
    weights::T3
    center::NTuple{2, Float64}
    distance::NTuple{2, Float64}

    function RadonFlexibleRectangle(size::NTuple{2, Integer}, in_height, out_height, weights; 
                                    center=_default_center(size), distance=hypot(size...) / 2)
        _check_rectangle(size, weights, in_height, out_height)
        distance = distance isa Number ? (distance, distance) : Tuple(distance)
        sum(distance) > 0 || throw(ArgumentError("the sum of both distances has to be positive, but they are $distance"))
        return new{typeof(in_height), typeof(out_height), typeof(weights)}(size, in_height, out_height, weights, Tuple(center), distance) 
    end
end
RadonFlexibleRectangle(size::NTuple{2, Integer}, in_height, out_height; kwargs...) = 
    RadonFlexibleRectangle(size, in_height, out_height, in_height .* 0 .+ 1; kwargs...)
RadonFlexibleRectangle(N::Integer, args...; kwargs...) = RadonFlexibleRectangle((N, N), args...; kwargs...)


"""
    RadonFlexibleCone(size, in_points, out_points, weights; center, distance)

Arbitrary rays through a 3D volume, e.g. for cone beam tomography. In contrast to all other geometries, a ray can pass several slices of the volume.

Each ray is a straight line through two points. The first point is on the plane which has the distance
`distance[1]` to the rotational axis, on the side where the rays enter. The second one is on the plane with the distance `distance[2]` on the opposite side.

- `size` is a tuple with the size of the input array for `radon`.
- `in_points` is a tuple `(height, z)` with the position of each ray on the first plane, with respect to the center of rotation. 
  `height` is the same direction as for [`RadonFlexibleRectangle`](@ref), and `z` is the direction of the rotational axis.
- `out_points` is the tuple `(height, z)` for the second plane.
- `weights` can weight each of the rays with different strength. The default is 1.
- `center` is the center of rotation in pixels. The values do not need to be integers. Per default `center = size .÷ 2 .+ 1`
- `distance` is a tuple with both distances, or a single number if they are the same. The default is half of the diagonal of a slice.
  The full line through both points is considered, even if a point is within the volume.

`height`, `z` and `weights` are matrices with the size `(n, m)` of the detector, the sinogram has the size `(n, length(angles), m)`.
They are broadcasted, so a number is the same for all rays, and a vector for the height and a row vector for z 
describe a regular detector.

A cone beam with a point source and a flat detector with `401 × 201` pixels, where the source has a distance of 1000 pixels to the rotational axis, and the 
detector 500 pixels: 
`RadonFlexibleCone((200, 200, 100), (0, 0), (-200:200, (-100:100)'), distance=(1000, 500))`

See [`radon`](@ref) and [`backproject`](@ref) how to apply. 
Without `μ`, `backproject` is much faster on a GPU if the rays form such a regular grid, i.e. if `height` only depends on the first dimension, and `z` is 
equally spaced along the second one.

# Example
```jldoctest
julia> geometry = RadonFlexibleCone((4, 4, 4), (0, 0), (-1:1, (-1:0)'), distance=100);

julia> sinogram = radon(ones(4, 4, 4), [0, π/2]; geometry);

julia> size(sinogram)
(3, 2, 2)
```
"""
struct RadonFlexibleCone{I <: Tuple{Any, Any}, O <: Tuple{Any, Any}, W} <: RadonGeometry
    size::NTuple{3, Int}
    in_points::I
    out_points::O
    weights::W
    center::NTuple{3, Float64}
    distance::NTuple{2, Float64}
    detector_size::NTuple{2, Int}

    function RadonFlexibleCone(size::NTuple{3, Integer}, in_points::Tuple{Any, Any}, out_points::Tuple{Any, Any}, weights=1; 
                               center=_default_center(size), distance=hypot(size[1], size[2]) / 2)
        all(>(0), size) || throw(ArgumentError("the size of the volume has to be positive, but is $size"))
        length(center) == 3 || throw(ArgumentError("center requires three values, but is $center"))
        distance = distance isa Number ? (distance, distance) : Tuple(distance)
        sum(distance) > 0 || throw(ArgumentError("the sum of both distances has to be positive, but they are $distance"))
        arrays = (in_points..., out_points..., weights)
        all(x -> x isa Number || ndims(x) ≤ 2, arrays) || throw(ArgumentError("the points and weights have to be numbers, vectors or matrices"))
        detector_axes = try
            Broadcast.broadcast_shape(map(axes, arrays)...)
        catch
            throw(DimensionMismatch("the sizes of the points and weights $(map(Base.size, arrays)) do not fit together. " * 
                                    "They have to be broadcastable to the size of the detector. For a regular detector, the height is a vector and z a row vector like `z'`"))
        end
        detector_size = (map(length, detector_axes)..., 1, 1)[1:2]
        return new{typeof(in_points), typeof(out_points), typeof(weights)}(size, in_points, out_points, weights, Tuple(center), distance, detector_size)
    end
end


# size of the image
_image_size(geometry::Union{RadonParallelCircle, RadonFlexibleCircle}) = (geometry.N, geometry.N)
_image_size(geometry::Union{RadonParallelRectangle, RadonFlexibleRectangle}) = geometry.size

# size of the 3D arrays, where `Nz` is the third dimension of the other array. Only the cone does not need it
_volume_size(geometry::RadonGeometry, Nz) = (_image_size(geometry)..., Nz)
_volume_size(geometry::RadonFlexibleCone, Nz) = geometry.size
_sinogram_size(geometry::RadonGeometry, n_angles, Nz) = (length(geometry.in_height), n_angles, Nz)
_sinogram_size(geometry::RadonFlexibleCone, n_angles, Nz) = (geometry.detector_size[1], n_angles, geometry.detector_size[2])

const RadonCircle = Union{RadonParallelCircle, RadonFlexibleCircle}
const RadonRectangle = Union{RadonParallelRectangle, RadonFlexibleRectangle}
const RadonParallel = Union{RadonParallelCircle, RadonParallelRectangle}
const RadonFlexible = Union{RadonFlexibleCircle, RadonFlexibleRectangle}
