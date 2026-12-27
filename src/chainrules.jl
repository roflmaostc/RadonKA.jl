# Differentiation rules. The extensions for other AD packages use the same functions.
#
# `_radon`, `_backproject` and `_filter_sinogram` are linear in the first argument. The derivatives with respect to the 
# angles, the geometry and μ are not implemented.

# The adjoint operator with the same arguments
_adjoint(::typeof(_radon)) = _backproject
_adjoint(::typeof(_backproject)) = _radon
# real(F⁻¹ * D * F) is symmetric if D is real
_adjoint(::typeof(_filter_sinogram)) = (sinogram, filter) -> _filter_sinogram(sinogram, conj.(filter))

# The gradient of dot(ȳ, _filter_sinogram(sinogram, filter)) with respect to the filter
function _filter_gradient(sinogram, filter, ȳ)
    spectrum = conj.(fft(sinogram, (1,))) .* fft(ȳ, (1,)) ./ size(ȳ, 1)
    gradient = fftshift(vec(sum(spectrum, dims=Tuple(2:ndims(ȳ)))))
    gradient = eltype(filter) <: Real ? real(gradient) : gradient
    # the filter can be on the CPU, even if the sinogram is on the GPU 
    return filter isa Union{Array, AbstractRange} ? Array(gradient) : gradient
end

# Forward mode: better an error than a wrong derivative
_check_constant(Δ) = nothing
function _check_constant(Δ::Union{Number, AbstractArray{<:Number}})
    iszero(Δ) || throw(ArgumentError(
        "RadonKA.jl only supports derivatives with respect to the image or the sinogram, but not with respect to the angles, the geometry or μ"))
    return nothing
end

@non_differentiable _ramp_filter(::Any...)

for f in (:_radon, :_backproject)
    @eval function ChainRulesCore.frule((_, Δ, Δs...), ::typeof($f), array::AbstractArray, angles, geometry, μ)
        foreach(_check_constant, Δs)
        res = $f(array, angles, geometry, μ)
        return res, Δ isa AbstractZero ? ZeroTangent() : $f(unthunk(Δ), angles, geometry, μ)
    end

    @eval function ChainRulesCore.rrule(::typeof($f), array::AbstractArray, angles, geometry, μ)
        res = $f(array, angles, geometry, μ)
        function pullback(ȳ)
            ad = _adjoint($f)(unthunk(ȳ), angles, geometry, μ)
            return NoTangent(), ad, NoTangent(), NoTangent(), NoTangent()
        end
        return res, pullback
    end
end

function ChainRulesCore.frule((_, Δ, Δfilter), ::typeof(_filter_sinogram), sinogram::AbstractArray, filter::AbstractVector)
    res = _filter_sinogram(sinogram, filter)
    ∂sinogram = Δ isa AbstractZero ? ZeroTangent() : _filter_sinogram(unthunk(Δ), filter)
    ∂filter = Δfilter isa AbstractVector ? _filter_sinogram(sinogram, Δfilter) : ZeroTangent()
    return res, ∂sinogram + ∂filter
end

function ChainRulesCore.rrule(::typeof(_filter_sinogram), sinogram::AbstractArray, filter::AbstractVector)
    project = ProjectTo(filter)
    function pullback(Δ)
        ȳ = unthunk(Δ)
        ∂filter = @thunk project(_filter_gradient(sinogram, filter, ȳ))
        return NoTangent(), _adjoint(_filter_sinogram)(ȳ, filter), ∂filter
    end
    return _filter_sinogram(sinogram, filter), pullback
end
