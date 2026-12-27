export radon, radon!

# as many rays as possible with a distance of 1
_default_geometry(img) = RadonParallelCircle(size(img, 1), -(size(img, 1) - 1)÷2:(size(img, 1) - 1)÷2)

# handle 2D
function radon(img::AbstractArray{T, 2}, angles::AbstractArray{T2, 1};
        geometry=_default_geometry(img), μ=nothing) where {T, T2}
    dropdims(radon(reshape(img, (size(img)..., 1)), angles; geometry, μ); dims=3)
end


"""
    radon(I, θs; <kwargs>)

Calculates the parallel Radon transform of the AbstractArray `I`.
Intuitively, the `radon` sums array entries  of `I` along ray paths.

The first two dimensions are y and x. The third dimension is z, the rotational axis.
The Radon transform is rotated around the pixel `size(I, 1) ÷ 2 + 1`, so there
is always an integer center pixel!
Per default, `size(I, 1)` and `size(I, 2)` have to be equal and only the part within a circle is considered. 
See [`RadonParallelRectangle`](@ref) for the full image and for other shapes.
Works either with a `AbstractArray{T, 3}` or `AbstractArray{T, 2}`.

`θs` is a vector or range storing the angles in radians.

In principle, all backends of KernelAbstractions.jl should work but are not tested. CUDA and CPU arrays are actively tested.
Both `radon` and [`backproject`](@ref) are differentiable with respect to `I`.

# Keywords
## `μ=nothing` - Attenuated Radon Transform
If `μ != nothing`, then the rays are attenuated with `exp(-μ * dist)` where `dist` 
is the distance to the circular boundary of the field of view, or to the edge of the image in case of the rectangular geometries.
`μ` is in units of pixel length. So `μ=1` corresponds to an attenuation of `exp(-1)` if propagated through one pixel.
If `isnothing(μ)`, then the rays are not attenuated.

`μ` can be also an array of the same size as `I` which allows for spatially varying attenuation. For example, `μ=0.01`  and `μ = ones(size(I)) * 0.01` are equivalent.
In practice there is a slight difference because we calculate the attenuation differently.

## `geometry = RadonParallelCircle(-(size(img,1)-1)÷2:(size(img,1)-1)÷2)`
This corresponds to a parallel Radon transform. 
See [`RadonGeometry`](@ref) for a full list of geometries. There is also the very flexible [`RadonFlexibleCircle`](@ref).

A ray exactly on the boundary between two pixels is assigned to the pixel with the higher index.

See also [`backproject`](@ref).

# Example
The reason the sinogram has the value `1.41421` for the diagonal ray `π/4` is,
that such a diagonal travels a longer distance through the pixel.
```jldoctest
julia> arr = zeros((4,4)); arr[3,3] = 1;

julia> radon(arr, [0, π/4, π/2])
3×3 Matrix{Float64}:
 0.0  0.0      0.0
 1.0  1.41421  1.0
 0.0  0.0      0.0
```

 ## Choose different detector
```jldoctest
julia> array = ones((6,6))
6×6 Matrix{Float64}:
 1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0
 1.0  1.0  1.0  1.0  1.0  1.0

julia> radon(array, [0])
5×1 Matrix{Float64}:
 1.0
 3.7320508075688767
 5.0
 3.7320508075688767
 1.0

julia> radon(array, [0], geometry=RadonParallelCircle(6, -2:2))
5×1 Matrix{Float64}:
 1.0
 3.7320508075688767
 5.0
 3.7320508075688767
 1.0

julia> radon(array, [0], geometry=RadonParallelCircle(6, -2:2:2))
3×1 Matrix{Float64}:
 1.0
 5.0
 1.0
```

 ## Apply some weights on the rays
```jldoctest
julia> array = ones((6,6));

julia> radon(array, [0], geometry=RadonParallelCircle(6, -2:2, [2,1,0,1,2]))
5×1 Matrix{Float64}:
 2.0
 3.7320508075688767
 0.0
 3.7320508075688767
 2.0
```
"""
function radon(img::AbstractArray{T, 3}, angles_T::AbstractVector;
        geometry=_default_geometry(img), μ=nothing) where {T}
    return _radon(img, angles_T, geometry, μ)
end

"""
    radon!(sinogram, I, θs; <kwargs>)

Same as [`radon`](@ref) but the result is stored in `sinogram`, which is overwritten and returned.
`sinogram` has the size `(length(geometry.in_height), length(θs))`, and `size(I, 3)` as third dimension if `I` is a 3D array. 
For [`RadonFlexibleCone`](@ref), the first and third dimension are the size of the detector.
It must not share memory with `I`.

# Examples
```jldoctest
julia> sinogram = zeros(5, 1);

julia> radon!(sinogram, ones(6, 6), [0]);

julia> sinogram
5×1 Matrix{Float64}:
 1.0
 3.7320508075688767
 5.0
 3.7320508075688767
 1.0
```
"""
function radon!(sinogram::AbstractArray{<:Any, 3}, img::AbstractArray{<:Any, 3}, angles::AbstractVector;
        geometry=_default_geometry(img), μ=nothing)
    _check_output_size(sinogram, _sinogram_size(geometry, length(angles), size(img, 3)))
    _radon!(sinogram, img, angles, geometry, μ)
    return sinogram
end

function radon!(sinogram::AbstractMatrix, img::AbstractMatrix, angles::AbstractVector; geometry=_default_geometry(img), μ=nothing)
    radon!(reshape(sinogram, (size(sinogram)..., 1)), reshape(img, (size(img)..., 1)), angles; geometry, μ)
    return sinogram
end

# the kernels write with @inbounds
_check_output_size(output, sz) = size(output) == sz || 
    throw(DimensionMismatch("size of the output is $(size(output)) but has to be $sz"))

function _radon(img::AbstractArray{T, 3}, angles::AbstractVector, geometry::RadonGeometry, μ) where {T <: Union{Float32, Float64}}
    sinogram = similar(img, _sinogram_size(geometry, length(angles), size(img, 3)))
    _radon!(sinogram, img, angles, geometry, μ)
    return sinogram
end

# Optimized methods for the number types which are supported by GPUs
function _radon!(sinogram::AbstractArray{T, 3}, img::AbstractArray{T, 3}, angles_T::AbstractVector, 
                 geometry::RadonGeometry, μ) where {T <: Union{Float32, Float64}}
    _check_image_size(img, geometry)
    @assert length(geometry.in_height) == length(geometry.weights) "Each ray requires a weight"
    geometry isa RadonFlexible && @assert length(geometry.in_height) == length(geometry.out_height)
    _check_μ_size(μ, size(img)...)
    angles, weights = _to_device(img, angles_T), _to_device(img, geometry.weights)

    n_rays = length(angles) * length(weights)
    backend = KernelAbstractions.get_backend(img)
    method! = _prefer_packed(backend, n_rays, size(img, 1), size(img, 2), μ) ? _radon_packed! : _radon_direct!
    method!(sinogram, img, angles, weights, geometry, _convert_μ(μ, size(img), T))
    return nothing
end

# other number types
function _radon!(sinogram::AbstractArray{<:Any, 3}, img::AbstractArray{<:Any, 3}, angles::AbstractVector, geometry::RadonGeometry, μ)
    sinogram .= _radon(img, angles, geometry, μ)
    return nothing
end

# Copies of the image are only worth it if there are enough rays. The numbers are measured
function _prefer_packed(backend, n_rays, N₁, N₂, μ)
    N = max(N₁, N₂)
    backend isa KernelAbstractions.CPU && return n_rays ≥ 10 * N
    # The cache of a GPU is sufficient for small images. An array μ needs to be copied too
    return n_rays ≥ (N ≤ 256 ? 64 : μ isa AbstractArray ? 24 : 8) * N
end

function _check_image_size(img, geometry::RadonCircle)
    @assert size(img, 1) == size(img, 2) "Arrays has to be quadratically shaped. See `RadonParallelRectangle` for other shapes"
    @assert size(img, 1) == geometry.N
end
function _check_image_size(img, geometry::RadonRectangle)
    (size(img, 1), size(img, 2)) == geometry.size || 
        throw(DimensionMismatch("size of the image is $((size(img, 1), size(img, 2))) but the geometry has the size $(geometry.size)"))
end

# other number types
_radon(img::AbstractArray{T, 3}, angles::AbstractVector, geometry::RadonGeometry, μ) where T = 
    _radon_reference(img, angles, geometry, μ)

# the Radon transform is linear with real coefficients
_radon(img::AbstractArray{<:Complex, 3}, angles::AbstractVector, geometry::RadonGeometry, μ) =
    complex.(_radon(real.(img), angles, geometry, μ), _radon(imag.(img), angles, geometry, μ))

# coordinates, angles and results are not integers
_radon(img::AbstractArray{<:Integer, 3}, angles::AbstractVector, geometry::RadonGeometry, μ) =
    _radon(float.(img), angles, geometry, μ)
