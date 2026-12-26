export RadonGeometry, RadonParallelCircle, RadonFlexibleCircle, RadonParallelRectangle, RadonFlexibleRectangle

"""
    abstract type RadonGeometry end

Abstract supertype for all geometries which are supported by `radon` and `backproject`.

List of geometries:
* [`RadonParallelCircle`](@ref)
* [`RadonFlexibleCircle`](@ref)
* [`RadonParallelRectangle`](@ref)
* [`RadonFlexibleRectangle`](@ref)

The circles only consider the part of a quadratic image within the largest circle around the center.
The rectangles consider all pixels of an image with an arbitrary size.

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
4×2 view(::Array{Float64, 3}, :, :, 1) with eltype Float64:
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


# size of the image
_image_size(geometry::Union{RadonParallelCircle, RadonFlexibleCircle}) = (geometry.N, geometry.N)
_image_size(geometry::Union{RadonParallelRectangle, RadonFlexibleRectangle}) = geometry.size

const RadonCircle = Union{RadonParallelCircle, RadonFlexibleCircle}
const RadonRectangle = Union{RadonParallelRectangle, RadonFlexibleRectangle}
const RadonParallel = Union{RadonParallelCircle, RadonParallelRectangle}
const RadonFlexible = Union{RadonFlexibleCircle, RadonFlexibleRectangle}
