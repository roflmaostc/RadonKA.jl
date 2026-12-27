module RadonKAEnzymeCoreExt

using RadonKA: _radon, _backproject, _radon!, _backproject!, _filter_sinogram, _adjoint, _filter_gradient, _check_constant
using EnzymeCore: Annotation, Active, BatchDuplicated, BatchDuplicatedNoNeed, Const, Duplicated, DuplicatedNoNeed, make_zero
using EnzymeCore.EnzymeRules: EnzymeRules, needs_primal, needs_shadow, overwritten, width

const Projector = Union{typeof(_radon), typeof(_backproject)}
const InplaceProjector = Union{typeof(_radon!), typeof(_backproject!)}
const Operator = Union{Projector, typeof(_filter_sinogram)}

_shadows(x::Union{Duplicated, DuplicatedNoNeed}) = (x.dval,)
_shadows(x::Union{BatchDuplicated, BatchDuplicatedNoNeed}) = x.dval

# With runtime activity, constant arrays are marked by a shadow which is identical to the value
_is_constant(::Const, k) = true
_is_constant(x::Annotation, k) = _shadows(x)[k] === x.val

# The derivatives with respect to the angles and μ are not implemented. Enzyme can't always prove that they are constant, so an 
# error would be too strict in reverse mode. They are NaN instead of a wrong zero.
# The value is loaded at runtime, because the fast math optimizations of Enzyme can replace a constant NaN by 0.
const UNKNOWN = Ref(NaN)
_unknown_derivative(::Const) = nothing
_unknown_derivative(x::Active{<:AbstractFloat}) = oftype(x.val, UNKNOWN[])
_unknown_derivative(x::Active) = make_zero(x.val)
function _unknown_derivative(x::Union{Duplicated{T}, BatchDuplicated{T}}) where T
    if T <: DenseArray{<:Union{AbstractFloat, Complex}}
        foreach(k -> _is_constant(x, k) || fill!(_shadows(x)[k], UNKNOWN[]), eachindex(_shadows(x)))
    end
    return nothing
end

# Forward mode
function _derivative(f::Projector, x, args, k)
    foreach(arg -> _is_constant(arg, k) || _check_constant(_shadows(arg)[k]), args)
    return f(_is_constant(x, k) ? zero(x.val) : _shadows(x)[k], map(arg -> arg.val, args)...)
end

function _derivative(f::typeof(_filter_sinogram), x, (filter,), k)
    ∂y = f(_is_constant(x, k) ? zero(x.val) : _shadows(x)[k], filter.val)
    return _is_constant(filter, k) ? ∂y : ∂y .+ f(x.val, _shadows(filter)[k])
end

function EnzymeRules.forward(config, f::Const{<:Operator}, ::Type{<:Annotation}, x::Annotation{<:AbstractArray}, args::Vararg{Annotation})
    y = needs_primal(config) ? f.val(x.val, map(arg -> arg.val, args)...) : nothing
    needs_shadow(config) || return y
    shadows = ntuple(k -> _derivative(f.val, x, args, k), Val(width(config)))
    if width(config) == 1
        return needs_primal(config) ? Duplicated(y, shadows[1]) : shadows[1]
    end
    return needs_primal(config) ? BatchDuplicated(y, shadows) : shadows
end

# Reverse mode
_accumulate_filter!(f::Projector, x, args, values, ȳ, k) = nothing
function _accumulate_filter!(f::typeof(_filter_sinogram), x, (filter,), values, ȳ, k)
    _is_constant(filter, k) || (_shadows(filter)[k] .+= _filter_gradient(x, values[1], ȳ))
    return nothing
end

function EnzymeRules.augmented_primal(config, f::Const{<:Operator}, ::Type{<:Annotation}, x::Annotation{<:AbstractArray}, 
                                      args::Vararg{Annotation, N}) where N
    y = f.val(x.val, map(arg -> arg.val, args)...)
    shadows = needs_shadow(config) ? ntuple(_ -> zero(y), Val(width(config))) : nothing
    # Copy the arguments which are modified before the reverse pass. Only the filter needs x.
    saved = ntuple(k -> overwritten(config)[k + 2] ? deepcopy(args[k].val) : nothing, Val(N))
    saved_x = f.val isa Projector || !overwritten(config)[2] ? nothing : copy(x.val)
    return EnzymeRules.AugmentedReturn(needs_primal(config) ? y : nothing, 
                                       isnothing(shadows) || width(config) > 1 ? shadows : shadows[1], 
                                       (shadows, saved_x, saved))
end

function EnzymeRules.reverse(config, f::Const{<:Operator}, ::Type{<:Annotation}, (shadows, saved_x, saved), 
                             x::Annotation{<:AbstractArray}, args::Vararg{Annotation, N}) where N
    if !isnothing(shadows)
        values = ntuple(k -> isnothing(saved[k]) ? args[k].val : saved[k], Val(N))
        for (k, ȳ) in enumerate(shadows)
            _is_constant(x, k) || (_shadows(x)[k] .+= _adjoint(f.val)(ȳ, values...))
            _accumulate_filter!(f.val, isnothing(saved_x) ? x.val : saved_x, args, values, ȳ, k)
            fill!(ȳ, 0)
        end
    end
    f.val isa Projector || return (nothing, nothing)
    return (nothing, map(_unknown_derivative, args)...)
end


# In-place versions: y = A * x
_out_of_place(::typeof(_radon!)) = _radon
_out_of_place(::typeof(_backproject!)) = _backproject

function EnzymeRules.forward(config, f!::Const{<:InplaceProjector}, ::Type{<:Annotation}, y::Annotation{<:AbstractArray}, 
                             x::Annotation{<:AbstractArray}, args::Vararg{Annotation})
    if !(y isa Const)
        for k in 1:width(config)
            _is_constant(y, k) || copyto!(_shadows(y)[k], _derivative(_out_of_place(f!.val), x, args, k))
        end
    end
    f!.val(y.val, x.val, map(arg -> arg.val, args)...)
    return nothing
end

function EnzymeRules.augmented_primal(config, f!::Const{<:InplaceProjector}, ::Type{<:Annotation}, y::Annotation{<:AbstractArray}, 
                                      x::Annotation{<:AbstractArray}, args::Vararg{Annotation, N}) where N
    f!.val(y.val, x.val, map(arg -> arg.val, args)...)
    saved = ntuple(k -> overwritten(config)[k + 3] ? deepcopy(args[k].val) : nothing, Val(N))
    return EnzymeRules.AugmentedReturn(nothing, nothing, saved)
end

function EnzymeRules.reverse(config, f!::Const{<:InplaceProjector}, ::Type{<:Annotation}, saved, y::Annotation{<:AbstractArray}, 
                             x::Annotation{<:AbstractArray}, args::Vararg{Annotation, N}) where N
    y isa Const && return (nothing, nothing, map(_ -> nothing, args)...)
    values = ntuple(k -> isnothing(saved[k]) ? args[k].val : saved[k], Val(N))
    for k in 1:width(config)
        _is_constant(y, k) && continue
        ȳ = _shadows(y)[k]
        _is_constant(x, k) || (_shadows(x)[k] .+= _adjoint(_out_of_place(f!.val))(ȳ, values...))
        # the previous values of y were overwritten
        fill!(ȳ, 0)
    end
    return (nothing, nothing, map(_unknown_derivative, args)...)
end

end
