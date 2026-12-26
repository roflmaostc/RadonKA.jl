module RadonKAMooncakeExt

using RadonKA: RadonKA, RadonGeometry, _radon, _backproject, _filter_sinogram, _ramp_filter, _adjoint, _filter_gradient, _check_constant
using Mooncake: Mooncake, @is_primitive, @mooncake_overlay, @zero_derivative, CoDual, Dual, MinimalCtx, NoRData, 
                primal, tangent, zero_fcodual, zero_rdata

const Numbers = Union{Float32, Float64, ComplexF32, ComplexF64}
# e.g. slices of an array
const Wrapped = Union{SubArray, Base.ReshapedArray}

# The derivatives with respect to the angles and μ are not implemented. In reverse mode we don't know whether somebody needs them, 
# so they are NaN instead of a wrong zero.
_unknown_derivative(x::CoDual{<:AbstractFloat}) = oftype(primal(x), NaN)
function _unknown_derivative(x::CoDual{<:DenseArray{<:Numbers}})
    fill!(tangent(x), NaN)
    return NoRData()
end
_unknown_derivative(x::CoDual) = zero_rdata(primal(x))

# `DenseArray` includes arrays on the GPU
for f in (:_radon, :_backproject)
    @eval @is_primitive MinimalCtx Tuple{typeof($f), DenseArray{<:Numbers, 3}, AbstractVector, RadonGeometry, Any}

    @eval function Mooncake.frule!!(::Dual{typeof($f)}, x::Dual{<:DenseArray}, args::Vararg{Dual, 3})
        foreach(_check_constant ∘ tangent, args)
        values = map(primal, args)
        return Dual($f(primal(x), values...), $f(tangent(x), values...))
    end

    @eval function Mooncake.rrule!!(::CoDual{typeof($f)}, x::CoDual{<:DenseArray}, args::Vararg{CoDual, 3})
        values = map(primal, args)
        y = zero_fcodual($f(primal(x), values...))
        function pullback(::NoRData)
            tangent(x) .+= _adjoint($f)(tangent(y), values...)
            return NoRData(), NoRData(), map(_unknown_derivative, args)...
        end
        return y, pullback
    end
end

@is_primitive MinimalCtx Tuple{typeof(_filter_sinogram), DenseArray{<:Union{Float32, Float64}}, DenseVector{<:Numbers}}

function Mooncake.frule!!(::Dual{typeof(_filter_sinogram)}, x::Dual, filter::Dual)
    dy = _filter_sinogram(tangent(x), primal(filter)) .+ _filter_sinogram(primal(x), tangent(filter))
    return Dual(_filter_sinogram(primal(x), primal(filter)), dy)
end

function Mooncake.rrule!!(::CoDual{typeof(_filter_sinogram)}, x::CoDual, filter::CoDual)
    y = zero_fcodual(_filter_sinogram(primal(x), primal(filter)))
    function pullback(::NoRData)
        tangent(x) .+= _adjoint(_filter_sinogram)(tangent(y), primal(filter))
        tangent(filter) .+= _filter_gradient(primal(x), primal(filter), tangent(y))
        return NoRData(), NoRData(), NoRData()
    end
    return y, pullback
end

@zero_derivative MinimalCtx Tuple{typeof(_ramp_filter), Type, Integer}

# The rules only support arrays without a wrapper
@mooncake_overlay RadonKA._radon(img::Wrapped, angles::AbstractVector, geometry::RadonGeometry, μ) = 
    RadonKA._radon(copy(img), angles, geometry, μ)
@mooncake_overlay RadonKA._backproject(sinogram::Wrapped, angles::AbstractVector, geometry::RadonGeometry, μ) = 
    RadonKA._backproject(copy(sinogram), angles, geometry, μ)
@mooncake_overlay RadonKA._filter_sinogram(sinogram::Wrapped, filter::AbstractVector) = 
    RadonKA._filter_sinogram(copy(sinogram), filter)
@mooncake_overlay RadonKA._filter_sinogram(sinogram::DenseArray, filter::Union{Wrapped, AbstractRange}) = 
    RadonKA._filter_sinogram(sinogram, collect(filter))

end
