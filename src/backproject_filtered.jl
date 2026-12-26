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
    backproject_filtered(sinogram, θs; 
                            geometry, μ, filter, fast)

Reconstruct the image from the `sinogram` using the filtered backprojection algorithm.

* `filter=nothing`: The filter to be applied in Fourier space. If `nothing`, a ramp filter is used. `filter` should be a 1D array of the same length as the sinogram.

* `fast=false`: If `true`, use the specialized implementation for the backprojection.

See [`radon`](@ref) for the explanation of the keyword arguments
"""
function backproject_filtered(sinogram::AbstractArray{T}, θs::AbstractVector;
        geometry=RadonParallelCircle(size(sinogram,1) + 1,-(size(sinogram,1))÷2:(size(sinogram,1))÷2), μ=nothing,
        filter=nothing, fast=false) where {T}
    _backproject(sinogram, θs, geometry, μ, filter, T; fast)
end


function _backproject(sinogram, θs, geometry, μ, filter::Nothing, ::Type{T}; fast=false) where {T}
    filter = similar(sinogram, (size(sinogram, 1),))
    filter .= rr(T, (size(sinogram, 1), )) 

    p = plan_fft(sinogram, (1,))
    sinogram = real(inv(p) * (p * sinogram .* ifftshift(filter)))
    return backproject(sinogram, θs; geometry, μ, fast)
end


function _backproject(sinogram, θs, geometry, μ, filter::AbstractArray, ::Type{T}; fast=false) where {T}
    p = plan_fft(sinogram, (1,))
    # filter might be a normal vector or a range whereas the sinogram is a CuArray. fix it.
    filter_device = similar(sinogram, eltype(filter), size(filter))
    filter_device .= typeof(filter_device)(filter)
    filter = filter_device
    sinogram = real(inv(p) * (p * sinogram .* ifftshift(filter)))
    return backproject(sinogram, θs; geometry, μ, fast)
end
