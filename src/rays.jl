# Ray driven methods: Each ray is followed through the image.
#
# * Start and end of a ray are calculated in closed form. In between, the ray is marched in slabs
#   of unit length along its dominant axis. In each slab a ray touches at most two pixels.
#   Hence, there is (almost) no divergence between neighbouring rays and the position is
#   calculated from the slab index. Rounding errors do not accumulate.
# * The shape of the image and the circle only matter for start and end (`_ray`).
# * All methods (also the pixel driven ones) evaluate exactly the same operator, the intersection length of 
#   a ray with each pixel. They only differ in the way they access the memory:
#     - `direct`: no copies at all. The fastest method if there are only a few rays.
#     - `packed`: the image is copied into padded buffers, one of them transposed. Neighbouring rays always access 
#        neighbouring memory, independent of the angle. Several slices along z share the same geometry.
#        For `backproject`, atomic operations are required. They are cheap if neighbouring rays update neighbouring pixels
#        at the same time, see `_march_lockstep`.
#     - `private`: only for `backproject` on the CPU. Each task has its own buffer, so no atomic operations are required.

# Number of slices which are processed at once by `_radon_packed`.
_slices_radon(backend, Nz) = Nz == 1 ? Val(1) : Val(4)
# vector registers and caches are large
_slices_radon(backend::KernelAbstractions.CPU, Nz) = _batch_slices(Nz)
# For `_backproject_private`, the buffers should fit into the caches of the CPU
_slices_private(N₁, N₂, Nz) = N₁ * N₂ > 200^2 && Nz > 8 ? Val(8) : _batch_slices(Nz)

# large groups are beneficial because neighbouring rays and angles access the same memory.
# 1024 is the limit for CUDA and AMDGPU, other backends might have lower limits
_workgroupsize(backend) =
    nameof(typeof(backend)) in (:CUDABackend, :ROCBackend) ? (32, 32) : (32, 8)

# ---------------------------------------------------------------------------------------------
# storage: `VecElement` guarantees the alignment for vectorized loads
const Packed{K, T} = NTuple{K, VecElement{T}}

@inline _pack(x::NTuple{K, T}) where {K, T} = map(VecElement, x)
@inline _unpack(x::Packed) = map(v -> v.value, x)
@inline _zeros(::Val{K}, ::Type{T}) where {K, T} = ntuple(_ -> zero(T), Val(K))

# K = 1: each element stores a pixel and its successor, so only one load is required
_packed_type(::Val{1}, ::Type{T}) where T = Packed{2, T}
_packed_type(::Val{K}, ::Type{T}) where {K, T} = Packed{K, T}

@inline function _load_first(A, o, ::Val{1})
    @inbounds x = A[o]
    return (x[1].value,)
end
@inline function _load_first(A, o, ::Val{K}) where K
    return @inbounds _unpack(A[o])
end

# Pixels are addressed with `(row, i)`. `row` is the offset of the current slab, `i` the index along the minor axis.
# The packed buffers have a padding of one pixel, and the minor axis is their first dimension.
@inline _load_two(A, row, i, ::Val{1}) = (@inbounds x = A[row + i]; ((x[1].value,), (x[2].value,)))
@inline _load_two(A, row, i, ::Val{K}) where K = 
    @inbounds(_unpack(A[row + i])), @inbounds(_unpack(A[row + i + Int32(1)]))

# padded buffer for a single slice
struct BufferSlice{A}
    data::A
end
@inline _index(A::BufferSlice, row, i) = row + i
@inline _is_valid(A::BufferSlice, row, i) = true
@inline _load_two(A::BufferSlice, row, i, ::Val{1}) = 
    (@inbounds(A.data[row + i]),), (@inbounds(A.data[row + i + Int32(1)]),)

# one slice of an image without any padding. `n` is the number of pixels along the minor axis
struct ImageSlice{A}
    data::A
    stride::Int32
    n::Int32
end
@inline _index(A::ImageSlice, row, i) = row + i * A.stride
@inline _pixel(A::ImageSlice{<:AbstractArray{T}}, row, i) where T = 
    _is_valid(A, row, i) ? (@inbounds A.data[_index(A, row, i)]) : zero(T)
# the weight of pixels outside of the image is 0 up to rounding errors
@inline _is_valid(A::ImageSlice, row, i) = (Int32(1) ≤ i ≤ A.n) & checkbounds(Bool, A.data, _index(A, row, i))

@inline _load_two(A::ImageSlice, row, i, ::Val{1}) = 
    (_pixel(A, row, i),), (_pixel(A, row, i + Int32(1)),)

# padded buffer with K slices, used for both orientations
struct StridedBuffer{A}
    data::A
    stride::Int32
    offset::Int32
end
@inline _index(A::StridedBuffer, row, i) = A.offset + row + i * A.stride
@inline _load_two(A::StridedBuffer, row, i, ::Val{1}) = 
    @inbounds(_unpack(A.data[_index(A, row, i)])), @inbounds(_unpack(A.data[_index(A, row, i + Int32(1))]))
@inline _load_two(A::StridedBuffer, row, i, ::Val{K}) where K = 
    @inbounds(_unpack(A.data[_index(A, row, i)])), @inbounds(_unpack(A.data[_index(A, row, i + Int32(1))]))

# s + wa * a + wb * b, the weights are either the same for all slices or different
@inline _add_two(s::NTuple{K, T}, wa::T, a, wb::T, b) where {K, T} =
    @inline map((s, a, b) -> muladd(wb, b, muladd(wa, a, s)), s, a, b)
@inline _add_two(s::NTuple{K, T}, wa::NTuple{K, T}, a, wb::NTuple{K, T}, b) where {K, T} =
    @inline map((s, wa, a, wb, b) -> muladd(wb, b, muladd(wa, a, s)), s, wa, a, wb, b)
@inline _add_one(s::NTuple{K, T}, wa::T, a) where {K, T} =
    @inline map((s, a) -> muladd(wa, a, s), s, a)

# Returns the nearest integer `i` of x and `x - i`.
# Adding 1.5 * 2^23 shifts the integer part into the last bits of the mantissa.
# That's cheaper than `floor` and the conversion to an integer, which both have a low throughput on GPUs.
@inline function _nearest(x::Float32)
    m = x + 1.5f0 * 2f0^23
    return reinterpret(Int32, m) - reinterpret(Int32, 1.5f0 * 2f0^23), x - (m - 1.5f0 * 2f0^23)
end
@inline function _nearest(x::Float64)
    m = x + 1.5 * 2.0^52
    return (reinterpret(Int64, m) - reinterpret(Int64, 1.5 * 2.0^52)) % Int32, x - (m - 1.5 * 2.0^52)
end
@inline function _nearest(x::T) where T
    i = round(x)
    return unsafe_trunc(Int32, i), x - i
end

# ---------------------------------------------------------------------------------------------
# geometry
# all coordinates here are relative to the center of rotation. Grid lines are located at `k + 1/2`

# The part of the image which is considered
struct CircleRegion{T}
    radius::T
end

struct RectangleRegion{T}
    # The heights of the rays are given at this distance from the center. All pixels are closer
    distance::T
    # edges of the image for both dimensions
    lo::NTuple{2, T}
    hi::NTuple{2, T}
    # center of rotation relative to the closest pixel
    shift::NTuple{2, T}
end

_center_pixel(geometry::RadonCircle) = (geometry.N ÷ 2 + 1, geometry.N ÷ 2 + 1)
_center_pixel(geometry::RadonRectangle) = round.(Int, geometry.center)

_region(geometry::RadonCircle, ::Type{T}) where T = CircleRegion(T((geometry.N - 1) ÷ 2))
function _region(geometry::RadonRectangle, ::Type{T}) where T
    center = _center_pixel(geometry)
    return RectangleRegion{T}(_rectangle_distance(geometry), 0.5 .- center, geometry.size .+ 0.5 .- center, geometry.center .- center)
end
# slightly larger, therefore no pixel is close to this distance
_rectangle_distance(geometry) = ceil(_corner_distance(geometry.size, geometry.center)) + 4

# tolerance for rays exactly on grid lines
_tie_tolerance(geometry, ::Type{T}) where T = T(4 * maximum(_image_size(geometry)) * eps(T))

# Angles like `Float32(π/2)` are meant to be parallel to the axis.
# The deviation is smaller than the precision of the coordinates.
@inline function _sincos_snapped(α::T) where T
    s, c = sincos(α)
    tol = 4 * eps(T)
    abs(s) < tol && return zero(T), copysign(one(T), c)
    abs(c) < tol && return copysign(one(T), s), zero(T)
    return s, c
end

"""
    _ray(region, hin, hout, s, c, tol)

Parametrization of the ray. `τ` is the distance along the dominant axis, starting with 0 at the entrance.

Returns
- `first_dominant`: whether the first dimension is the dominant one
- `p, q`: start point of the ray in the dominant and the minor axis
- `σ`: marching direction (±1) along the dominant axis
- `g`: slope, so the minor coordinate is `q + g * τ`
- `ℓ`: length of the ray per `τ`
- `φ`: `τ` of the first grid line of the dominant axis
- `τend`: `τ` where the tracing stops
"""
@inline function _ray(region::CircleRegion{T}, hin::T, hout::T, s::T, c::T, tol::T) where T
    radius = region.radius
    half = T(0.5)
    xstart = sqrt(max(zero(T), radius^2 - hin^2)) + half
    xend = -sqrt(max(zero(T), radius^2 - hout^2))

    x₀ = c * xstart - s * hin
    y₀ = s * xstart + c * hin
    dx = c * xend - s * hout - x₀
    dy = s * xend + c * hout - y₀

    first_dominant = abs(dx) ≥ abs(dy)
    p, q, dp, dq = first_dominant ? (x₀, y₀, dx, dy) : (y₀, x₀, dy, dx)

    τgoal = abs(dp)
    σ = ifelse(dp > 0, one(T), -one(T))
    g = dq / τgoal
    ag = abs(g)
    ℓ = sqrt(one(T) + g^2)

    # first intersection with the grid lines of the dominant and minor axis.
    # The next ones are at φ + k and (ψ + k) / ag
    pgrid = p * σ + half
    φ = floor(pgrid) + one(T) - pgrid
    qgrid = ifelse(g ≥ 0, q, -q) + half
    ψ = floor(qgrid) + one(T) - qgrid

    # The reference implementation only stops at grid lines: 
    # Either at the first one behind the goal, or if this is already outside of the circle, at the last one
    # before the goal.
    kp = max(zero(T), ceil(τgoal - φ))
    kq = max(zero(T), ceil(τgoal * ag - ψ))
    τp, τq = φ + kp, (ψ + kq) / ag
    τnext = min(τp, τq)
    τlast = max(ifelse(kp ≥ 1, φ + kp - one(T), zero(T)), 
                ifelse(kq ≥ 1, (ψ + kq - one(T)) / ag, zero(T)))
    # One coordinate of the intersection is exactly on the grid. This is important because the circle and the
    # outermost grid lines are tangential.
    pnext = ifelse(τp ≤ τq, floor(pgrid) + kp + half, p * σ + τnext)
    qnext = ifelse(τp ≤ τq, abs(muladd(g, τnext, q)), floor(qgrid) + kq + half)
    τend = ifelse(pnext^2 + qnext^2 ≤ (radius + half)^2, τnext, τlast)
    return first_dominant, p, q, σ, g, ℓ, φ, τend
end

@inline function _ray(region::RectangleRegion{T}, hin::T, hout::T, s::T, c::T, tol::T) where T
    half = T(0.5)
    x₀ = c * region.distance - s * hin + region.shift[1]
    y₀ = s * region.distance + c * hin + region.shift[2]
    dx = -2 * c * region.distance + s * (hin - hout)
    dy = -2 * s * region.distance - c * (hin - hout)

    first_dominant = abs(dx) ≥ abs(dy)
    p, q, dp, dq = first_dominant ? (x₀, y₀, dx, dy) : (y₀, x₀, dy, dx)
    (plo, qlo), (phi, qhi) = first_dominant ? (region.lo, region.hi) : (reverse(region.lo), reverse(region.hi))
    σ = ifelse(dp > 0, one(T), -one(T))
    g = dq / abs(dp)

    # The ray is within the image in the range where it is within both intervals
    pstart, pend = ifelse(σ > 0, plo, phi), ifelse(σ > 0, phi, plo)
    qstart, qend = ifelse(g > 0, qlo, qhi), ifelse(g > 0, qhi, qlo)
    # rays exactly on a grid line belong to the pixel with the higher index
    hits = !iszero(g) || (qlo ≤ q + tol && q + tol < qhi)
    τp, τq = (pstart - p) * σ, iszero(g) ? T(-Inf) : (qstart - q) / g
    τa = max(τp, τq)
    τb = min((pend - p) * σ, iszero(g) ? T(Inf) : (qend - q) / g)
    if !(hits && τa < τb)
        # length 0 in the first pixel
        return first_dominant, plo + half, qlo + half, one(T), zero(T), one(T), half, zero(T)
    end
    # One of the coordinates is exactly at the edge of the image
    q = ifelse(τp ≥ τq, muladd(g, τa, q), qstart)
    p = ifelse(τp ≥ τq, pstart, muladd(σ, τa, p))
    pgrid = p * σ + half
    φ = floor(pgrid) + one(T) - pgrid
    return first_dominant, p, q, σ, g, sqrt(one(T) + g^2), φ, τb - τa
end


# ---------------------------------------------------------------------------------------------
# absorption
# `_attenuate` converts the length within the lower and the upper pixel of a slab into weights.
# `up` indicates whether the ray first crosses the lower pixel. `length` is `nothing` if the slab is fully crossed.
# The intensity `I` at the start of the slab is updated.
# As in the reference implementation, the attenuation is evaluated where the ray leaves the pixel.

struct NoAbsorption end
struct ConstantAbsorption{T}
    μ::T
end
# The same specialized for one ray. The intensity decreases by the factor `f` in each slab 
struct RayAbsorption{T}
    m::T
    f::T
end
struct ArrayAbsorption{A, T}
    μ::A
    ℓ::T
end
@inline _prepare(a::NoAbsorption, ℓ) = a
@inline _prepare(a::ConstantAbsorption, ℓ) = RayAbsorption(a.μ * ℓ, exp(-a.μ * ℓ))
@inline _prepare(μ, ℓ) = ArrayAbsorption(μ, ℓ)

@inline _initial_intensity(::NoAbsorption, ::Val{K}, ::Type{T}) where {K, T} = nothing
@inline _initial_intensity(::RayAbsorption, ::Val{K}, ::Type{T}) where {K, T} = one(T)
@inline _initial_intensity(::ArrayAbsorption, ::Val{K}, ::Type{T}) where {K, T} = ntuple(_ -> one(T), Val(K))

@inline _attenuate(::NoAbsorption, I, row, i, length, wlo, whi, up, K) = wlo, whi, I

@inline function _attenuate(a::RayAbsorption, I, row, i, length, wlo, whi, up, K)
    Iend = I * (isnothing(length) ? a.f : exp(-a.m * length))
    # intensity where the ray changes from one pixel to the other one
    Imid = (wlo > 0) & (whi > 0) ? I * exp(-a.m * ifelse(up, wlo, whi)) : Iend
    return wlo * ifelse(up, Imid, Iend), whi * ifelse(up, Iend, Imid), Iend
end

@inline function _attenuate(a::ArrayAbsorption, I, row, i, length, wlo::T, whi::T, up, K) where T
    μlo, μhi = _load_two(a.μ, row, i, K)
    Ione = @inline map(one, I)
    flo = wlo > 0 ? (@inline map(μ -> exp(-μ * wlo * a.ℓ), μlo)) : Ione
    fhi = whi > 0 ? (@inline map(μ -> exp(-μ * whi * a.ℓ), μhi)) : Ione
    Iend = @inline map((I, a, b) -> I * a * b, I, flo, fhi)
    Wlo = @inline map((I, Iend, a) -> wlo * ifelse(up, I * a, Iend), I, Iend, flo)
    Whi = @inline map((I, Iend, b) -> whi * ifelse(up, Iend, I * b), I, Iend, fhi)
    return Wlo, Whi, Iend
end


# ---------------------------------------------------------------------------------------------
# ray marching
# `op(state, row, i, wlo, whi)` handles the pixels `i` and `i + 1` of the current slab.

# slab which is only partially crossed by the ray. `ginv` is `1 / abs(g)` or 0 for rays parallel to an axis
@inline function _partial_slab(op::F, state, I, absorption, row, q::T, g, ginv, τa, τb, K) where {F, T}
    qa, qb = muladd(g, τa, q), muladd(g, τb, q)
    qlo, qhi = min(qa, qb), max(qa, qb)
    cell = floor(qlo)
    length = max(zero(T), τb - τa)
    # part of the ray above the grid line
    whi = min(length, max(zero(T), (qhi - cell - one(T)) * ginv))
    i = unsafe_trunc(Int32, cell)
    wlo, whi, I = _attenuate(absorption, I, row, i, length, length - whi, whi, g ≥ 0, K)
    return op(state, row, i, wlo, whi), I
end

# slab which is completely crossed
@inline function _full_slab(op::F, state, I, absorption, row, k::T, q, g, ginv, bias, K) where {F, T}
    i, f = _nearest(muladd(k, g, q))
    whi = max(zero(T), muladd(f, ginv, bias))
    wlo, whi, I = _attenuate(absorption, I, row, i, nothing, one(T) - whi, whi, g ≥ 0, K)
    return op(state, row, i, wlo, whi), I
end

# Index of the pixel (dominant axis) where the ray starts. `position + σ * φ` is the first grid line, so apart from rounding errors
# it is an integer. `floor(position)` is not reliable, a tiny `φ` can be lost and then the full ray is shifted by one pixel.
@inline function _first_slab(position::T, σ, φ) where T
    grid_line = unsafe_trunc(Int32, round(muladd(σ, φ, position)))
    return ifelse(σ > 0, grid_line - Int32(1), grid_line)
end

# `P` is the distance in memory between two slabs, `row₀` the offset of the slab 0. `n_slabs` is the size of the image.
@inline function _march(op::F, state, absorption, P::Int32, row₀::Int32, n_slabs::Int32, first_dominant, params, 
                        p::T, q, σ, g, ℓ, φ, τend, K) where {F, T}
    absorption = _prepare(absorption, ℓ)
    I = _initial_intensity(absorption, K, T)
    midp, midq = first_dominant ? params.mid : reverse(params.mid)
    row = _first_slab(p + midp, σ, φ) * P + row₀
    step = ifelse(σ > 0, P, -P)
    q += midq
    # deterministic result for rays which are exactly on a grid line
    q = ifelse(iszero(g), floor(q + params.tol) + T(0.5), q)
    ginv = ifelse(iszero(g), zero(T), inv(abs(g)))

    state, I = _partial_slab(op, state, I, absorption, row, q, g, ginv, zero(T), min(φ, τend), K)
    τend > φ || return state

    n = floor(τend - φ)
    row += step
    # Lower end of the ray within the first full slab. Shifted by 1/2 to use `_nearest` instead of `floor`
    qlo = muladd(g, φ, q) + min(g, zero(T)) - T(0.5)
    # The weight of the upper pixel is `max(0, (f + 1/2 + abs(g) - 1) / abs(g))`
    bias = ifelse(iszero(g), zero(T), one(T) - ginv / 2)

    k = zero(T)
    # unrolled to reduce the loop overhead
    while k + T(4) ≤ n
        Base.Cartesian.@nexprs 4 u -> begin
            state, I = _full_slab(op, state, I, absorption, row, k, qlo, g, ginv, bias, K)
            row += step
            k += one(T)
        end
    end
    while k < n
        state, I = _full_slab(op, state, I, absorption, row, k, qlo, g, ginv, bias, K)
        row += step
        k += one(T)
    end
    state, _ = _partial_slab(op, state, I, absorption, row, q, g, ginv, φ + n, max(φ + n, τend), K)
    return state
end

# Same as `_march`, but all rays pass a slab at the same iteration. 
# Hence, neighbouring rays of a workgroup access neighbouring pixels at the same time, and the GPU merges them.
@inline function _march_lockstep(op::F, state, absorption, P::Int32, row₀::Int32, n_slabs::Int32, first_dominant, params, 
                                 p::T, q, σ, g, ℓ, φ, τend, K) where {F, T}
    absorption = _prepare(absorption, ℓ)
    I = _initial_intensity(absorption, K, T)
    midp, midq = first_dominant ? params.mid : reverse(params.mid)
    first_slab = _first_slab(p + midp, σ, φ)
    # number of slabs before the ray starts
    n_before = ifelse(σ > 0, first_slab - Int32(1), n_slabs - first_slab)
    row = ifelse(σ > 0, Int32(1), n_slabs) * P + row₀
    step = ifelse(σ > 0, P, -P)
    q += midq
    q = ifelse(iszero(g), floor(q + params.tol) + T(0.5), q)
    ginv = ifelse(iszero(g), zero(T), inv(abs(g)))

    for j in Int32(0):n_slabs-Int32(1)
        # end of the slab
        τ = φ + T(j - n_before)
        if j ≥ n_before && τ - one(T) < τend
            state, I = _partial_slab(op, state, I, absorption, row, q, g, ginv, max(zero(T), τ - one(T)), min(τend, τ), K)
        end
        row += step
    end
    return state
end

# accumulate along the ray
struct Gather{K, A}
    img::A
    Gather{K}(img::A) where {K, A} = new{K, A}(img)
end
@inline function (op::Gather{K})(acc, row, i, wlo, whi) where K
    if K == 1 || wlo isa Tuple
        a, b = _load_two(op.img, row, i, Val(K))
        return _add_two(acc, wlo, a, whi, b)
    end
    acc = _add_one(acc, wlo, _load_first(op.img, row + i, Val(K)))
    # memory bandwidth is the bottleneck, avoid the load if possible
    if whi > 0
        acc = _add_one(acc, whi, _load_first(op.img, row + i + Int32(1), Val(K)))
    end
    return acc
end

@inline _scalar(w::Number) = w
@inline _scalar(w::Tuple{Any}) = w[1]

# distribute the value along the ray with atomic operations
struct Scatter{A, T}
    img::A
    value::T
end
@inline function (op::Scatter)(state, row, i, wlo, whi)
    _scatter!(op.img, row, i, op.value * _scalar(wlo))
    _scatter!(op.img, row, i + Int32(1), op.value * _scalar(whi))
    return state
end
@inline function _scatter!(A, row, i, v)
    if !iszero(v) && _is_valid(A, row, i)
        @inbounds Atomix.@atomic A.data[_index(A, row, i)] += v
    end
    return nothing
end

# same without atomic operations and for K slices
struct PrivateScatter{A, V}
    img::A
    value::V
end
@inline function (op::PrivateScatter)(state, row, i, wlo, whi)
    _add_private!(op.img, _index(op.img, row, i), op.value, wlo)
    _add_private!(op.img, _index(op.img, row, i + Int32(1)), op.value, whi)
    return state
end
@inline function _add_private!(A, o, value::NTuple{K, T}, w::T) where {K, T}
    if !iszero(w)
        @inbounds A.data[o] = _pack(_add_one(_unpack(A.data[o]), w, value))
    end
    return nothing
end
@inline function _add_private!(A, o, value::NTuple{K, T}, w::NTuple{K, T}) where {K, T}
    @inbounds A.data[o] = _pack(@inline map(muladd, w, value, _unpack(A.data[o])))
    return nothing
end


# ---------------------------------------------------------------------------------------------
# kernels

@inline _get_or_zero(A::AbstractArray{T}, i, j, k) where T =
    checkbounds(Bool, A, i, j, k) ? (@inbounds A[i, j, k]) : zero(T)

# all constants which are required for the rays
struct RayParameters{T, R}
    # center pixel of the image. Shifted by 1/2, so `floor` returns the index of a pixel
    mid::NTuple{2, T}
    region::R
    tol::T
end

# copy K slices into the padded normal and transposed buffers
# K = 0: a single slice without packing
@kernel function pack_image_kernel!(A, @Const(img), z₀, ::Val{K}, ::Val{transposed}) where {K, transposed}
    m, n = @index(Global, NTuple)
    i, j = transposed ? (n - 1, m - 1) : (m - 1, n - 1)
    a = _get_or_zero(img, i, j, z₀ + 1)
    if K == 0
        @inbounds A[m, n] = a
    elseif K == 1
        b = transposed ? _get_or_zero(img, i, j + 1, z₀ + 1) : _get_or_zero(img, i + 1, j, z₀ + 1)
        @inbounds A[m, n] = _pack((a, b))
    else
        @inbounds A[m, n] = _pack(ntuple(k -> _get_or_zero(img, i, j, z₀ + k), Val(K)))
    end
end

@inline _select(a, first_dominant) = a
# Select the array where the first dimension is the minor axis
@inline _select(a::Tuple, first_dominant) = first_dominant ? a[2] : a[1]
@inline _select_slice(a, first_dominant) = a
@inline _select_slice(a::Tuple, first_dominant) = BufferSlice(_select(a, first_dominant))

@kernel function radon_packed_kernel!(sinogram::AbstractArray{T}, @Const(A), @Const(At), absorption,
                                      @Const(weights), @Const(in_height), @Const(out_height), @Const(angles),
                                      params, z₀, ::Val{K}, march::F) where {T, K, F}
    i, iangle = @index(Global, NTuple)
    @inbounds s, c = _sincos_snapped(angles[iangle])
    @inbounds first_dominant, p, q, σ, g, ℓ, φ, τend = 
        _ray(params.region, in_height[i], out_height[i], s, c, params.tol)

    img = first_dominant ? At : A
    acc = march(Gather{K}(img), _zeros(Val(K), T), _select(absorption, first_dominant), 
                size(img, 1) % Int32, Int32(1), (size(img, 2) - 3) % Int32, first_dominant, params, p, q, σ, g, ℓ, φ, τend, Val(K))

    @inbounds w = weights[i] * ℓ
    Base.Cartesian.@nexprs 16 k -> begin
        if k ≤ K && z₀ + k ≤ size(sinogram, 3)
            @inbounds sinogram[i, iangle, z₀ + k] = w * acc[min(k, K)]
        end
    end
end

# strides and offset to access one slice of an image along the ray
@inline function _slice_layout(img, first_dominant, iz)
    N₁, N₂ = size(img, 1) % Int32, size(img, 2) % Int32
    row₀ = ((iz - 1) * size(img, 1) * size(img, 2)) % Int32 - N₁
    return first_dominant ? (Int32(1), N₁, N₂, row₀) : (N₁, Int32(1), N₁, row₀)
end
@inline _image_slice(a, stride, n) = a
@inline _image_slice(a::AbstractArray, stride, n) = ImageSlice(a, stride, n)

@kernel function radon_direct_kernel!(sinogram::AbstractArray{T}, @Const(img), absorption,
                                      @Const(weights), @Const(in_height), @Const(out_height), @Const(angles),
                                      params) where T
    i, iangle, iz = @index(Global, NTuple)
    @inbounds s, c = _sincos_snapped(angles[iangle])
    @inbounds first_dominant, p, q, σ, g, ℓ, φ, τend = 
        _ray(params.region, in_height[i], out_height[i], s, c, params.tol)

    P, stride, n, row₀ = _slice_layout(img, first_dominant, iz)
    acc = _march(Gather{1}(ImageSlice(img, stride, n)), _zeros(Val(1), T), _image_slice(absorption, stride, n), 
                 P, row₀, n, first_dominant, params, p, q, σ, g, ℓ, φ, τend, Val(1))
    @inbounds sinogram[i, iangle, iz] = weights[i] * ℓ * acc[1]
end

@kernel function scatter_direct_kernel!(img::AbstractArray{T}, @Const(sinogram), absorption,
                                        @Const(weights), @Const(in_height), @Const(out_height), @Const(angles),
                                        params) where T
    i, iangle, iz = @index(Global, NTuple)
    @inbounds s, c = _sincos_snapped(angles[iangle])
    @inbounds first_dominant, p, q, σ, g, ℓ, φ, τend = 
        _ray(params.region, in_height[i], out_height[i], s, c, params.tol)

    P, stride, n, row₀ = _slice_layout(img, first_dominant, iz)
    @inbounds value = weights[i] * ℓ * sinogram[i, iangle, iz]
    _march(Scatter(ImageSlice(img, stride, n), value), nothing, _image_slice(absorption, stride, n), 
           P, row₀, n, first_dominant, params, p, q, σ, g, ℓ, φ, τend, Val(1))
end

@kernel function scatter_lockstep_kernel!(A::AbstractArray{T}, At, @Const(sinogram), absorption,
                                          @Const(weights), @Const(in_height), @Const(out_height), @Const(angles),
                                          params, iz) where T
    i, iangle = @index(Global, NTuple)
    @inbounds s, c = _sincos_snapped(angles[iangle])
    @inbounds first_dominant, p, q, σ, g, ℓ, φ, τend = 
        _ray(params.region, in_height[i], out_height[i], s, c, params.tol)

    @inbounds value = weights[i] * ℓ * sinogram[i, iangle, iz]
    img = first_dominant ? At : A
    _march_lockstep(Scatter(BufferSlice(img), value), nothing, _select_slice(absorption, first_dominant), 
                    size(img, 1) % Int32, Int32(1), (size(img, 2) - 3) % Int32, first_dominant, params, 
                    p, q, σ, g, ℓ, φ, τend, Val(1))
end

@kernel function merge_kernel!(img, @Const(A), @Const(At), iz)
    i, j = @index(Global, NTuple)
    @inbounds img[i, j, iz] = A[i + 1, j + 1] + At[j + 1, i + 1]
end

# One work item handles all rays of several angles and has its own buffer. Only reasonable for the CPU
@kernel function scatter_private_kernel!(buffers, @Const(sinogram), absorption, @Const(weights), @Const(in_height), 
                                         @Const(out_height), @Const(angles), params, z₀, K)
    chunk = @index(Global)
    n_angles, n_chunks = length(angles), size(buffers, 3)
    first_angle, last_angle = (chunk - 1) * n_angles ÷ n_chunks + 1, chunk * n_angles ÷ n_chunks
    _scatter_private!(buffers, chunk, first_angle:last_angle, sinogram, absorption, weights, in_height, out_height, 
                      angles, params, z₀, K)
end

const ANGLES_PER_BLOCK = 16
# the pixels below a block of rays need about 512 KiB, which fits into the L2 cache
_rays_per_block(::Type{T}, P₁, P₂) where T = max(8, 2^19 ÷ (max(P₁, P₂) * sizeof(T)))

@inline _strided(a, stride) = a
@inline _strided(a::AbstractArray, stride) = StridedBuffer(a, stride, Int32(0))

function _scatter_private!(buffers::AbstractArray{Packed{K, T}}, chunk, angle_range, sinogram, absorption, weights, 
                           in_height, out_height, angles, params, z₀, ::Val{K}) where {K, T}
    P = size(buffers, 1) % Int32
    offset = ((chunk - 1) * size(buffers, 1) * size(buffers, 2)) % Int32
    fill!(view(buffers, :, :, chunk), _pack(_zeros(Val(K), T)))
    # The buffer is larger than the cache. Neighboring rays of a few successive angles access almost the same pixels,
    # so they are processed together.
    n_rays = length(weights)
    n_block = _rays_per_block(Packed{K, T}, size(buffers, 1), size(buffers, 2))
    for angle_block in Iterators.partition(angle_range, ANGLES_PER_BLOCK), i₀ in 1:n_block:n_rays, iangle in angle_block
        @inbounds s, c = _sincos_snapped(angles[iangle])
        for i in i₀:min(i₀ + n_block - 1, n_rays)
            @inbounds first_dominant, p, q, σ, g, ℓ, φ, τend = 
                _ray(params.region, in_height[i], out_height[i], s, c, params.tol)
            @inbounds w = weights[i] * ℓ
            value = ntuple(k -> w * _get_or_zero(sinogram, i, iangle, z₀ + k), Val(K))
            step, stride = first_dominant ? (Int32(1), P) : (P, Int32(1))
            _march(PrivateScatter(StridedBuffer(buffers, stride, offset), value), nothing, _strided(absorption, stride), 
                   step, Int32(1), Int32(0), first_dominant, params, p, q, σ, g, ℓ, φ, τend, Val(K))
        end
    end
    return nothing
end

@kernel function pack_private_kernel!(A, @Const(img), z₀, ::Val{K}) where K
    m, n = @index(Global, NTuple)
    @inbounds A[m, n] = _pack(ntuple(k -> _get_or_zero(img, m - 1, n - 1, z₀ + k), Val(K)))
end

@kernel function merge_private_kernel!(img::AbstractArray{T}, @Const(buffers), z₀, ::Val{K}) where {T, K}
    j = @index(Global)
    @inbounds for i in axes(img, 1)
        acc = _zeros(Val(K), T)
        for chunk in axes(buffers, 3)
            acc = map(+, acc, _unpack(buffers[i + 1, j + 1, chunk]))
        end
        for k in 1:min(K, size(img, 3) - z₀)
            img[i, j, z₀ + k] = acc[k]
        end
    end
end


# ---------------------------------------------------------------------------------------------
# host functions

_value(::Val{K}) where K = K

# CPU arrays or ranges to an array on the correct device
function _to_device(prototype::AbstractArray{T}, x) where T
    y = similar(prototype, T, (length(x),))
    y .= typeof(y)(x)
    return y
end

# the kernels access μ with @inbounds, so a wrong size reads out of bounds memory
_check_μ_size(μ, N₁, N₂, Nz) = nothing
function _check_μ_size(μ::AbstractArray, N₁, N₂, Nz)
    if (size(μ, 1), size(μ, 2), size(μ, 3)) != (N₁, N₂, Nz) || length(μ) != N₁ * N₂ * Nz
        throw(DimensionMismatch("size of μ is $(size(μ)) but has to match the size of the image $((N₁, N₂, Nz))"))
    end
    return nothing
end

function _ray_parameters(geometry, ::Type{T}) where T
    region = _region(geometry, T)
    return RayParameters{T, typeof(region)}(_center_pixel(geometry) .+ 1 // 2, region, _tie_tolerance(geometry, T))
end

_ray_heights(prototype, geometry::RadonParallel) = (h = _to_device(prototype, geometry.in_height); (h, h))
_ray_heights(prototype, geometry::RadonFlexible) = map(h -> _to_device(prototype, h), _sorted_heights(geometry))

# heights where the rays enter and exit the region
_sorted_heights(geometry::RadonParallel) = (geometry.in_height, geometry.in_height)
_sorted_heights(geometry::RadonFlexibleCircle) = (geometry.in_height, geometry.out_height)
function _sorted_heights(geometry::RadonFlexibleRectangle)
    # Extrapolate to the distance which is used in the kernels. Always Float64 because the points can be far away
    din, dout = geometry.distance
    d = _rectangle_distance(geometry)
    hin, hout = Float64.(Array(geometry.in_height)), Float64.(Array(geometry.out_height))
    slope = (hin .- hout) ./ (din + dout)
    return hin .+ (d - din) .* slope, hout .- (d - dout) .* slope
end

# all methods which follow the rays require the same arguments
function _ray_inputs(prototype, weights, geometry)
    in_height, out_height = _ray_heights(prototype, geometry)
    return weights, in_height, out_height
end

_absorption(prototype, μ::Nothing) = NoAbsorption()
_absorption(::AbstractArray{T}, μ::Number) where T = ConstantAbsorption(T(μ))
_absorption(prototype, μ::AbstractArray) = μ

# buffers for the absorption, are filled for each batch of slices
_absorption_buffer(prototype, μ, buffers) = _absorption(prototype, μ)
_absorption_buffer(prototype, μ::AbstractArray, buffers) = map(similar, buffers)

# correct shape and element type
_convert_μ(μ, sz, ::Type{T}) where T = μ
_convert_μ(μ::AbstractArray{T}, sz, ::Type{T}) where T = reshape(μ, sz)
_convert_μ(μ::AbstractArray, sz, ::Type{T}) where T = T.(reshape(μ, sz))

# padded buffers for the image and the transposed one
_packed_size((N₁, N₂)) = (N₁ + 3, N₂ + 3)

function _radon_packed(img::AbstractArray{T, 3}, angles, weights, geometry, μ, 
                       K=_slices_radon(KernelAbstractions.get_backend(img), size(img, 3))) where T
    backend = KernelAbstractions.get_backend(img)
    N₁, N₂, Nz = size(img)
    inputs = _ray_inputs(img, weights, geometry)
    params = _ray_parameters(geometry, T)
    sinogram = similar(img, (length(weights), length(angles), Nz))

    buffers = map(sz -> similar(img, _packed_type(K, T), _packed_size(sz)), ((N₁, N₂), (N₂, N₁)))
    absorption = _absorption_buffer(img, μ, buffers)
    # A single slice with an absorption array is limited by the access of the memory
    march, workgroupsize = μ isa AbstractArray && Nz == 1 ? (_march_lockstep, (32, 8)) : (_march, _workgroupsize(backend))
    kernel! = radon_packed_kernel!(backend, workgroupsize)
    for z₀ in 0:_value(K):Nz-1
        _pack_image!(backend, buffers, img, z₀, K)
        μ isa AbstractArray && _pack_image!(backend, absorption, μ, z₀, K)
        kernel!(sinogram, buffers..., absorption, inputs..., angles, params, z₀, K, march,
                ndrange=(size(sinogram, 1), size(sinogram, 2)))
    end
    KernelAbstractions.synchronize(backend)
    return sinogram
end

function _pack_image!(backend, buffers, img, z₀, K)
    pack! = pack_image_kernel!(backend)
    pack!(buffers[1], img, z₀, K, Val(false), ndrange=size(buffers[1]))
    pack!(buffers[2], img, z₀, K, Val(true), ndrange=size(buffers[2]))
    return nothing
end

function _radon_direct(img::AbstractArray{T, 3}, angles, weights, geometry, μ) where T
    backend = KernelAbstractions.get_backend(img)
    sinogram = similar(img, (length(weights), length(angles), size(img, 3)))
    radon_direct_kernel!(backend)(sinogram, img, _absorption(img, μ), _ray_inputs(img, weights, geometry)..., angles, 
                                  _ray_parameters(geometry, T), ndrange=size(sinogram))
    KernelAbstractions.synchronize(backend)
    return sinogram
end

function _backproject_direct(sinogram::AbstractArray{T, 3}, angles, weights, geometry, μ) where T
    backend = KernelAbstractions.get_backend(sinogram)
    img = fill!(similar(sinogram, (_image_size(geometry)..., size(sinogram, 3))), 0)
    scatter_direct_kernel!(backend)(img, sinogram, _absorption(sinogram, μ), _ray_inputs(sinogram, weights, geometry)..., 
                                    angles, _ray_parameters(geometry, T), ndrange=size(sinogram))
    KernelAbstractions.synchronize(backend)
    return img
end

function _backproject_lockstep(sinogram::AbstractArray{T, 3}, angles, weights, geometry, μ) where T
    backend = KernelAbstractions.get_backend(sinogram)
    (N₁, N₂), Nz = _image_size(geometry), size(sinogram, 3)
    inputs = _ray_inputs(sinogram, weights, geometry)
    params = _ray_parameters(geometry, T)
    img = similar(sinogram, (N₁, N₂, Nz))

    buffers = map(sz -> similar(sinogram, T, _packed_size(sz)), ((N₁, N₂), (N₂, N₁)))
    absorption = μ isa AbstractArray ? map(similar, buffers) : _absorption(sinogram, μ)
    kernel! = scatter_lockstep_kernel!(backend, (32, 8))
    # With several slices at once, the atomic operations need to access more memory than the cache of the GPU
    for iz in 1:Nz
        foreach(b -> fill!(b, 0), buffers)
        μ isa AbstractArray && _pack_image!(backend, absorption, μ, iz - 1, Val(0))
        kernel!(buffers..., sinogram, absorption, inputs..., angles, params, iz, ndrange=(size(sinogram, 1), size(sinogram, 2)))
        merge_kernel!(backend)(img, buffers..., iz, ndrange=(N₁, N₂))
    end
    KernelAbstractions.synchronize(backend)
    return img
end

# One buffer for each thread, but at most 2 GiB
function _n_chunks(::Type{T}, n_angles, N₁, N₂, Nz) where T
    bytes = N₁ * N₂ * sizeof(T) * _value(_slices_private(N₁, N₂, Nz))
    return clamp(2^31 ÷ bytes, 1, min(Threads.nthreads(), n_angles))
end

function _backproject_private(sinogram::AbstractArray{T, 3}, angles, weights, geometry, μ, 
                              n_chunks=_n_chunks(T, size(sinogram, 2), _image_size(geometry)..., size(sinogram, 3)), 
                              K=_slices_private(_image_size(geometry)..., size(sinogram, 3))) where T
    backend = KernelAbstractions.get_backend(sinogram)
    (N₁, N₂), Nz = _image_size(geometry), size(sinogram, 3)
    inputs = _ray_inputs(sinogram, weights, geometry)
    params = _ray_parameters(geometry, T)
    img = similar(sinogram, (N₁, N₂, Nz))
    
    buffers = similar(sinogram, Packed{_value(K), T}, (_packed_size((N₁, N₂))..., n_chunks))
    absorption = μ isa AbstractArray ? similar(buffers, _packed_size((N₁, N₂))) : _absorption(sinogram, μ)
    for z₀ in 0:_value(K):Nz-1
        μ isa AbstractArray && pack_private_kernel!(backend)(absorption, μ, z₀, K, ndrange=size(absorption))
        scatter_private_kernel!(backend, 1)(buffers, sinogram, absorption, inputs..., angles, params, z₀, K, ndrange=n_chunks)
        merge_private_kernel!(backend, 1)(img, buffers, z₀, K, ndrange=N₂)
    end
    KernelAbstractions.synchronize(backend)
    return img
end

# number of slices which are processed at once. 32 is too large for the tuple methods of Julia
_batch_slices(Nz) = Nz == 1 ? Val(1) : Nz ≤ 4 ? Val(4) : Nz ≤ 8 ? Val(8) : Val(16)
