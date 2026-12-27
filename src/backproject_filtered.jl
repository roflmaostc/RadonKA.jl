export backproject_filtered

# Real and imaginary part are filtered independently, otherwise the imaginary part would be dropped
function backproject_filtered(sinogram::AbstractArray{<:Complex}, θs::AbstractVector; kwargs...)
    return complex.(backproject_filtered(real.(sinogram), θs; kwargs...), 
                    backproject_filtered(imag.(sinogram), θs; kwargs...))
end

function backproject_filtered(sinogram::AbstractArray{<:Integer}, θs::AbstractVector; kwargs...)
    return backproject_filtered(float.(sinogram), θs; kwargs...)
end

"""
    backproject_filtered(sinogram, θs; <kwargs>)

Reconstruct the image from the `sinogram` using the filtered backprojection algorithm. The result is not normalized, so it is only correct up to a constant factor.

The filter assumes parallel rays with equal distances, there are no additional weights for fan and cone beams.

See also [`backproject`](@ref) and [`radon`](@ref).

# Keywords
* `filter=nothing`: The filter to be applied in Fourier space. If `nothing`, a ramp filter is used. `filter` should be a 1D array with the length `n = size(sinogram, 1)`,
  the zero frequency is at the index `n ÷ 2 + 1`.
* `geometry` and `μ`: the same as for [`backproject`](@ref).

# Example
```jldoctest
julia> angles = range(0, π, 101)[1:100];

julia> x = zeros(20, 20); x[8, 12] = 1;

julia> reconstruction = backproject_filtered(radon(x, angles), angles);

julia> argmax(reconstruction)
CartesianIndex(8, 12)
```
"""
function backproject_filtered(sinogram::AbstractArray{T}, θs::AbstractVector;
        geometry=RadonParallelCircle(size(sinogram,1) + 1,-(size(sinogram,1))÷2:(size(sinogram,1))÷2), μ=nothing,
        filter=nothing) where {T}
    _backproject_filtered(sinogram, θs, geometry, μ, filter, T)
end


function _backproject_filtered(sinogram, θs, geometry, μ, filter::Nothing, ::Type{T}) where {T}
    return backproject(_filter_sinogram(sinogram, _ramp_filter(T, size(sinogram, 1))), θs; geometry, μ)
end

function _backproject_filtered(sinogram, θs, geometry, μ, filter::AbstractArray, ::Type{T}) where {T}
    return backproject(_filter_sinogram(sinogram, filter), θs; geometry, μ)
end

# distance to the zero frequency, as with `fftshift`
_ramp_filter(::Type{T}, n) where T = T.(abs.((1:n) .- (n ÷ 2 + 1)))

# multiplies the Fourier transform along the first dimension with the filter
function _filter_sinogram(sinogram::AbstractArray, filter::AbstractVector)
    p = plan_fft(sinogram, (1,))
    return real(inv(p) * (p * sinogram .* ifftshift(_filter_to_device(sinogram, filter))))
end

# filter might be a normal vector or a range whereas the sinogram is a CuArray
_filter_to_device(sinogram, filter) = copyto!(similar(sinogram, eltype(filter), size(filter)), collect(filter))
