export backproject

# handle 2D
function backproject(sinogram::AbstractArray{T, 2}, angles::AbstractArray{T2, 1};
        geometry=RadonParallelCircle(size(sinogram,1) + 1,-(size(sinogram,1))÷2:(size(sinogram,1))÷2), μ=nothing) where {T, T2}
    view(backproject(reshape(sinogram, (size(sinogram)..., 1)), angles; geometry, μ), :, :, 1)
end


"""
    backproject(sinogram, θs; <kwargs>)

Conceptually the adjoint operation of [`radon`](@ref). Intuitively, the `backproject` smears rays back into the space.
See also [`radon`](@ref).

The method which is used internally depends on the arguments. It is the fastest for equally spaced rays, followed by all 
other rays which do not cross each other. If `μ` is an array it is slower.

For filtered backprojection see [`backproject_filtered`](@ref).

# Example
```jldoctest
julia> arr = zeros((5,2)); arr[2,:] .= 1; arr[4, :] .= 1
2-element view(::Matrix{Float64}, 4, :) with eltype Float64:
 1.0
 1.0

julia> backproject(arr, [0, π/2])
6×6 view(::Array{Float64, 3}, :, :, 1) with eltype Float64:
 0.0  0.0  0.0       0.0  0.0       0.0
 0.0  0.0  0.0       0.0  0.0       0.0
 0.0  0.0  2.0       1.0  2.0       0.732051
 0.0  0.0  1.0       0.0  1.0       0.0
 0.0  0.0  2.0       1.0  2.0       0.732051
 0.0  0.0  0.732051  0.0  0.732051  0.0

julia> arr = ones((2,1)); 

julia> backproject(arr, [0], geometry=RadonFlexibleCircle(10, [-3, 3], [0,0]))
10×10 view(::Array{Float64, 3}, :, :, 1) with eltype Float64:
 0.0  0.0  0.0       0.0       …  0.0        0.0       0.0       0.0
 0.0  0.0  0.0       0.0          0.0        0.0       0.0       0.0
 0.0  0.0  0.0       0.0          0.335172   0.0       0.0       0.0
 0.0  0.0  0.0       0.0          1.08455    0.0       0.0       0.0
 0.0  0.0  0.0       0.0          1.08455    0.0       0.0       0.0
 0.0  0.0  0.0       1.00552   …  0.0790376  1.00552   0.0       0.0
 0.0  0.0  0.0       1.08455      0.0        1.08455   0.0       0.0
 0.0  0.0  0.591307  0.493247     0.0        0.493247  0.591307  0.0
 0.0  0.0  0.700352  0.0          0.0        0.0       0.700352  0.0
 0.0  0.0  0.0       0.0          0.0        0.0       0.0       0.0
```
"""
function backproject(sinogram::AbstractArray{T, 3}, angles_T::AbstractVector;
        geometry=RadonParallelCircle(size(sinogram,1) + 1,-(size(sinogram,1))÷2:(size(sinogram,1))÷2), μ=nothing) where {T}
    return _backproject(sinogram, angles_T, geometry, μ)
end

# Optimized methods for the number types which are supported by GPUs
function _backproject(sinogram::AbstractArray{T, 3}, angles_T::AbstractVector, 
                      geometry::RadonGeometry, μ) where {T <: Union{Float32, Float64}}
    @assert size(sinogram, 2) == length(angles_T) "size of angles does not match sinogram size"
    @assert size(sinogram, 1) == length(geometry.in_height)
    geometry isa RadonFlexible && @assert size(sinogram, 1) == length(geometry.out_height)
    @assert size(sinogram, 1) == length(geometry.weights)
    sz = (_image_size(geometry)..., size(sinogram, 3))
    _check_μ_size(μ, sz...)
    μ = _convert_μ(μ, sz, T)
    angles, weights = _to_device(sinogram, angles_T), _to_device(sinogram, geometry.weights)
    isempty(sinogram) && return fill!(similar(sinogram, sz), 0)

    method, args = _backproject_method(KernelAbstractions.get_backend(sinogram), size(sinogram), sz, geometry, μ, T)
    return method(sinogram, angles, weights, geometry, μ, args...)::_result_type(sinogram)
end

# Select the fastest method. All of them return the same result up to rounding errors.
# The numbers are measured with a Ryzen 5900X and a RTX 3060.
function _backproject_method(backend, (n, n_angles, _), (N₁, N₂, Nz), geometry, μ, ::Type{T}) where T
    N = max(N₁, N₂)
    # The absorption is not implemented for the pixel driven methods if the entrance of a ray depends on the angle
    pixel_driven = isnothing(μ) || (μ isa Number && geometry isa RadonCircle)
    # Launching several kernels takes longer than following the rays of a tiny image
    N < 100 && return _backproject_direct, ()
    # The pixel driven methods always visit all pixels
    enough_rays = n ≥ (N ≤ 256 ? N ÷ 8 : N ÷ 40)
    if pixel_driven && enough_rays && !(Nz == 1 && N < 256)
        spacing = _equal_spacing(geometry, T)
        isnothing(spacing) || return _backproject_pixels, spacing
        # A single slice is faster with atomic operations
        order = Nz == 1 ? nothing : _ray_order(geometry)
        isnothing(order) || return _backproject_pixels_flexible, (order,)
    end
    if n * n_angles ≥ (N ≤ 256 ? 64 : Nz == 1 ? 8 : 32) * N
        return _backproject_lockstep, ()
    end
    return _backproject_direct, ()
end

function _backproject_method(backend::KernelAbstractions.CPU, (n, n_angles, _), (N₁, N₂, Nz), geometry, μ, ::Type{T}) where T
    N = max(N₁, N₂)
    # Each thread has its own copy of the image. Only worth it if there are enough rays, and if the memory is sufficient
    n_threads = Threads.nthreads()
    n_chunks = _n_chunks(T, n_angles, N₁, N₂, Nz)
    enough_memory = 2 * n_chunks ≥ min(n_threads, n_angles)
    # The sum of all copies takes a significant time unless there are many rays
    enough_memory && n * n_angles ≥ 12 * n_chunks * N && return _backproject_private, ()
    if isnothing(μ) && 2 * n ≥ N
        spacing = _equal_spacing(geometry, T)
        isnothing(spacing) || return _backproject_pixels, spacing
    end
    enough_memory && 2 * n * n_angles ≥ 3 * n_chunks * N && return _backproject_private, ()
    return _backproject_direct, ()
end

# other number types
_backproject(sinogram::AbstractArray{T, 3}, angles::AbstractVector, geometry::RadonGeometry, μ) where T = 
    _backproject_reference(sinogram, angles, geometry, μ)

# the backprojection is linear with real coefficients
_backproject(sinogram::AbstractArray{<:Complex, 3}, angles::AbstractVector, geometry::RadonGeometry, μ) =
    complex.(_backproject(real.(sinogram), angles, geometry, μ), _backproject(imag.(sinogram), angles, geometry, μ))

# coordinates, angles and results are not integers
_backproject(sinogram::AbstractArray{<:Integer, 3}, angles::AbstractVector, geometry::RadonGeometry, μ) =
    _backproject(float.(sinogram), angles, geometry, μ)

# define adjoint rules
function ChainRulesCore.rrule(::typeof(_backproject), array::AbstractArray, angles,
                              geometry, μ) 
    res = _backproject(array, angles, geometry, μ)
    function pb_backproject(ȳ)
        ad = _radon(unthunk(ȳ), angles, geometry, μ)
        return NoTangent(), ad, NoTangent(), NoTangent(), NoTangent()
    end
    return res, pb_backproject 
end
