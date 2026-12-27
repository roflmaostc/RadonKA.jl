module RadonKAReverseDiffExt

using RadonKA: RadonKA, RadonGeometry, _radon, _backproject, _filter_sinogram, _ramp_filter
using ReverseDiff: @grad_from_chainrules, TrackedArray, TrackedReal

const Tracked = Union{TrackedReal, AbstractArray{<:TrackedReal}}

for f in (:_radon, :_backproject)
    @eval @grad_from_chainrules RadonKA.$f(x::TrackedArray{<:Any, <:Any, 3}, angles::AbstractVector, geometry::RadonGeometry, μ)

    for T in (:(AbstractArray{<:Union{Float32, Float64}, 3}), :(AbstractArray{<:Complex, 3}), :(TrackedArray{<:Any, <:Any, 3}))
        @eval RadonKA.$f(x::$T, angles::AbstractVector, geometry::RadonGeometry, μ::Tracked) = throw(ArgumentError(
            "RadonKA.jl only supports derivatives with respect to the image or the sinogram, but not with respect to μ"))
    end
end

@grad_from_chainrules RadonKA._filter_sinogram(sinogram::TrackedArray, filter::AbstractVector)
@grad_from_chainrules RadonKA._filter_sinogram(sinogram::AbstractArray, filter::TrackedArray{<:Any, <:Any, 1})
@grad_from_chainrules RadonKA._filter_sinogram(sinogram::TrackedArray, filter::TrackedArray{<:Any, <:Any, 1})

# the filter itself is constant
RadonKA._ramp_filter(::Type{<:TrackedReal{V}}, n) where V = _ramp_filter(V, n)

end
