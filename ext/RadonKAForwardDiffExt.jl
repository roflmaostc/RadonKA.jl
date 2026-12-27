module RadonKAForwardDiffExt

using RadonKA: RadonKA, RadonGeometry, RadonFlexibleCone, _radon, _backproject, _filter_sinogram, _ramp_filter
using ForwardDiff: Dual, partials, value

const Duals = Union{Dual, AbstractArray{<:Dual}}

# The operators are linear, so they are applied to the values and to the partial derivatives. All of them are processed at once
# as additional slices, which is much faster than separate calls.
function _split(x::AbstractArray{Dual{Tag, V, P}}) where {Tag, V, P}
    components = similar(x, V, (size(x)..., P + 1))
    selectdim(components, ndims(x) + 1, 1) .= value.(x)
    for p in 1:P
        selectdim(components, ndims(x) + 1, p + 1) .= partials.(x, p)
    end
    return components
end

function _merge(components::AbstractArray{V, N}, ::Type{<:Dual{Tag, V₂, P}}) where {V, N, Tag, V₂, P}
    slices = ntuple(p -> selectdim(components, N, p), Val(P + 1))
    return Dual{Tag}.(slices...)
end

function _apply(f::F, components, angles, geometry, μ) where F
    n₁, n₂, n₃, n = size(components)
    res = f(reshape(components, n₁, n₂, :), angles, geometry, _repeat(μ, n))
    return reshape(res, size(res, 1), size(res, 2), n₃, n)
end
# the slices are not independent
_apply(f::F, components, angles, geometry::RadonFlexibleCone, μ) where F = 
    stack(p -> f(components[:, :, :, p], angles, geometry, μ), axes(components, 4))

_repeat(μ, n) = μ
_repeat(μ::AbstractArray, n) = repeat(μ, 1, 1, n)

for f in (:_radon, :_backproject)
    @eval function RadonKA.$f(x::AbstractArray{D, 3}, angles::AbstractVector, geometry::RadonGeometry, μ) where {V, P, D <: Dual{<:Any, V, P}}
        _check_real(angles, μ)
        components = _split(x)
        return _merge(_apply($f, components, angles, geometry, μ), D)
    end

    # Derivatives with respect to the angles or μ
    for T in (:(Union{Float32, Float64}), :Complex), (A, M) in ((:Any, :Duals), (:Dual, :Any), (:Dual, :Duals))
        @eval RadonKA.$f(x::AbstractArray{<:$T, 3}, angles::AbstractVector{<:$A}, geometry::RadonGeometry, μ::$M) = _check_real(angles, μ)
    end
end

RadonKA._filter_sinogram(x::AbstractArray{D}, filter::AbstractVector) where {D <: Dual} = _merge(_filter_sinogram(_split(x), filter), D)
RadonKA._filter_sinogram(x::AbstractArray, filter::AbstractVector{D}) where {D <: Dual} = _filter_duals(x, zero(x), filter)
RadonKA._filter_sinogram(x::AbstractArray{D}, filter::AbstractVector{D}) where {D <: Dual} = 
    _filter_duals(value.(x), _filter_sinogram(x, value.(filter)), filter)

# x with the partial derivatives of the filter, plus the partial derivatives of x with the filter
function _filter_duals(x, ∂x, filter::AbstractVector{Dual{Tag, V, P}}) where {Tag, V, P}
    ∂filter = ntuple(p -> _filter_sinogram(x, partials.(filter, p)), Val(P))
    return Dual{Tag}.(_filter_sinogram(x, value.(filter)), ntuple(p -> _partial.(∂x, p) .+ ∂filter[p], Val(P))...)
end
_partial(x, p) = partials(x, p)

# the filter itself is constant
RadonKA._ramp_filter(::Type{<:Dual{<:Any, V}}, n) where V = _ramp_filter(V, n)

_check_real(args...) = any(x -> x isa Duals, args) && throw(ArgumentError(
    "RadonKA.jl only supports derivatives with respect to the image or the sinogram, but not with respect to the angles or μ"))

end
