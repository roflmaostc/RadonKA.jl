export backproject, backproject!

# handle 2D
function backproject(sinogram::AbstractArray{T, 2}, angles::AbstractArray{T2, 1};
        geometry=RadonParallelCircle(size(sinogram,1) + 1,-(size(sinogram,1))÷2:(size(sinogram,1))÷2), μ=nothing) where {T, T2}
    dropdims(backproject(reshape(sinogram, (size(sinogram)..., 1)), angles; geometry, μ); dims=3)
end


"""
    backproject(sinogram, θs; <kwargs>)

The adjoint operation of [`radon`](@ref). Intuitively, the `backproject` smears rays back into the space.

`sinogram` has the size `(number of rays, length(θs))` or `(number of rays, length(θs), slices)`, and `θs` is a vector or range with the angles in radians.

The method which is used internally depends on the arguments. It is the fastest for equally spaced rays, followed by all 
other rays. If `μ` is an array it is slower.

See also [`backproject!`](@ref), [`radon`](@ref) and [`backproject_filtered`](@ref) for the reconstruction of an image.

# Keywords
* `geometry`: the same as for [`radon`](@ref). The size of the image is not known from the sinogram, the default is an even size `N = size(sinogram, 1) + 1`.
  Specify `RadonParallelCircle(N, -(N-1)÷2:(N-1)÷2)` for an image with an odd size `N`.
* `μ=nothing`: absorption of the rays, see [`radon`](@ref). If it is an array, it has the size of the image.

# Example
```jldoctest
julia> arr = zeros((5,2)); arr[2,:] .= 1; arr[4, :] .= 1
2-element view(::Matrix{Float64}, 4, :) with eltype Float64:
 1.0
 1.0

julia> backproject(arr, [0, π/2])
6×6 Matrix{Float64}:
 0.0  0.0  0.0       0.0  0.0       0.0
 0.0  0.0  0.0       0.0  0.0       0.0
 0.0  0.0  2.0       1.0  2.0       0.732051
 0.0  0.0  1.0       0.0  1.0       0.0
 0.0  0.0  2.0       1.0  2.0       0.732051
 0.0  0.0  0.732051  0.0  0.732051  0.0

julia> arr = ones((2,1)); 

julia> backproject(arr, [0], geometry=RadonFlexibleCircle(10, [-3, 3], [0,0]))
10×10 Matrix{Float64}:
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

"""
    backproject!(I, sinogram, θs; <kwargs>)

Same as [`backproject`](@ref) but the result is stored in `I`, which is overwritten and returned.
The default `geometry` is the one of `radon(I, θs)`, so it also works for odd sized images. `I` must not share memory with `sinogram`.

# Examples
```jldoctest
julia> angles = range(0, 2π, 5);

julia> x = ones(5, 5);

julia> sinogram = radon(x, angles);

julia> size(backproject!(x, sinogram, angles))
(5, 5)
```
"""
function backproject!(img::AbstractArray{<:Any, 3}, sinogram::AbstractArray{<:Any, 3}, angles::AbstractVector;
        geometry=_default_geometry(img), μ=nothing)
    _check_output_size(img, _volume_size(geometry, size(sinogram, 3)))
    _backproject!(img, sinogram, angles, geometry, μ)
    return img
end

function backproject!(img::AbstractMatrix, sinogram::AbstractMatrix, angles::AbstractVector; geometry=_default_geometry(img), μ=nothing)
    backproject!(reshape(img, (size(img)..., 1)), reshape(sinogram, (size(sinogram)..., 1)), angles; geometry, μ)
    return img
end

function _backproject(sinogram::AbstractArray{T, 3}, angles::AbstractVector, geometry::RadonGeometry, μ) where {T <: Union{Float32, Float64}}
    img = similar(sinogram, _volume_size(geometry, size(sinogram, 3)))
    _backproject!(img, sinogram, angles, geometry, μ)
    return img
end

# Optimized methods for the number types which are supported by GPUs
function _backproject!(img::AbstractArray{T, 3}, sinogram::AbstractArray{T, 3}, angles_T::AbstractVector, 
                       geometry::RadonGeometry, μ) where {T <: Union{Float32, Float64}}
    @assert size(sinogram, 2) == length(angles_T) "size of angles does not match sinogram size"
    @assert size(sinogram, 1) == length(geometry.in_height)
    geometry isa RadonFlexible && @assert size(sinogram, 1) == length(geometry.out_height)
    @assert size(sinogram, 1) == length(geometry.weights)
    _check_μ_size(μ, size(img)...)
    μ = _convert_μ(μ, size(img), T)
    angles, weights = _to_device(sinogram, angles_T), _to_device(sinogram, geometry.weights)
    if isempty(sinogram)
        fill!(img, 0)
        return nothing
    end

    method!, args = _backproject_method(KernelAbstractions.get_backend(sinogram), size(sinogram), size(img), geometry, μ, T)
    method!(img, sinogram, angles, weights, geometry, μ, args...)
    return nothing
end

# other number types
function _backproject!(img::AbstractArray{<:Any, 3}, sinogram::AbstractArray{<:Any, 3}, angles::AbstractVector, geometry::RadonGeometry, μ)
    img .= _backproject(sinogram, angles, geometry, μ)
    return nothing
end

# Select the fastest method. All of them return the same result up to rounding errors.
# The numbers are measured with a Ryzen 5900X and a RTX 3060.
function _backproject_method(backend, (n, n_angles, _), (N₁, N₂, Nz), geometry, μ, ::Type{T}) where T
    N = max(N₁, N₂)
    # Launching several kernels takes longer than following the rays of a tiny image
    N < 100 && return _backproject_direct!, ()
    # The pixel driven methods always visit all pixels, and the intensity at a pixel has to be known in advance
    enough_rays = n ≥ (N ≤ 256 ? N ÷ 8 : N ÷ 40)
    if !(μ isa AbstractArray) && enough_rays && !(Nz == 1 && N < 256)
        spacing = _equal_spacing(geometry, T)
        isnothing(spacing) || return _backproject_pixels!, spacing
        # A few slices are faster with atomic operations
        n ≤ FLEXIBLE_MAX_RAYS && Nz > (isnothing(μ) ? 2 : 3) && return _backproject_pixels_flexible!, ()
    end
    if n * n_angles ≥ (N ≤ 256 ? 64 : Nz == 1 ? 8 : 32) * N
        return _backproject_lockstep!, ()
    end
    return _backproject_direct!, ()
end

function _backproject_method(backend::KernelAbstractions.CPU, (n, n_angles, _), (N₁, N₂, Nz), geometry, μ, ::Type{T}) where T
    N = max(N₁, N₂)
    n_threads = Threads.nthreads()
    spacing = isnothing(μ) && 2 * n ≥ N ? _equal_spacing(geometry, T) : nothing
    if Nz > 4 && N > 150 && !(μ isa AbstractArray)
        # The buffers take a significant time unless there are many rays. In contrast to the pixel driven method
        # this time does not decrease with the number of threads
        many_rays = 2 * n * n_angles ≥ (isnothing(spacing) ? 8 : 8 + n_threads) * N
        many_rays && return _backproject_bands!, ()
    end
    # Each thread has its own copy of the image. Only worth it if there are enough rays, and if the memory is sufficient
    n_chunks = _n_chunks(T, n_angles, N₁, N₂, Nz)
    enough_memory = 2 * n_chunks ≥ min(n_threads, n_angles)
    # The sum of all copies takes a significant time too
    enough_memory && n * n_angles ≥ 12 * n_chunks * N && return _backproject_private!, ()
    isnothing(spacing) || return _backproject_pixels!, spacing
    enough_memory && 2 * n * n_angles ≥ 3 * n_chunks * N && return _backproject_private!, ()
    return _backproject_direct!, ()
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
