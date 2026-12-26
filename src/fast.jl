# Specialized implementation of `radon` and `backproject` behind the keyword `fast=true`.
#
# It evaluates exactly the same operator (intersection length of a ray with each pixel) as the
# reference implementation in `radon.jl` and `backproject.jl` but it is organized differently:
#
# * Start and end of a ray are calculated in closed form. In between, the ray is marched in slabs
#   of unit length along its dominant axis. In each slab a ray touches at most two pixels.
#   Hence, there is (almost) no divergence between neighbouring rays and the position is
#   calculated from the slab index. Rounding errors do not accumulate.
# * The image is copied into padded scratch buffers, one of them transposed.
#   Neighbouring rays always access neighbouring memory, independent of the angle.
# * Slices along z share the same geometry. `FAST_NZ` slices are processed at once.
# * For equally spaced parallel rays, the intersection length of a ray with a pixel is a
#   trapezoidal function of their distance. Then the backprojection is evaluated
#   for each pixel and does not need atomic operations.
# * Other rays which do not cross each other are handled in `fast_flexible.jl`.

# number of slices which are processed at once
const FAST_NZ = 4
# same for the ray driven backprojection
const FAST_NZ_SCATTER = 32
# number of angles which are processed at once in the pixel driven backprojection.
# The corresponding part of the sinogram should fit into the cache.
const FAST_NANGLES = 128

# large groups are beneficial because neighbouring rays and angles access the same memory.
# 1024 is the limit for CUDA and AMDGPU, other backends might have lower limits
_fast_workgroupsize(backend) =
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

# one slice of an array where the slices are stored along the first dimension
struct FastSlice{A}
    data::A
    k::Int32
    n::Int32
end
@inline Base.getindex(A::FastSlice, o::Int32) = @inbounds A.data[(o - Int32(1)) * A.n + A.k]

@inline _load_two(A::FastSlice, o, ::Val{1}) = (A[o],), (A[o + Int32(1)],)
@inline function _load_two(A, o, ::Val{1})
    @inbounds x = A[o]
    return (x[1].value,), (x[2].value,)
end
@inline function _load_two(A, o, ::Val{K}) where K
    return @inbounds(_unpack(A[o])), @inbounds(_unpack(A[o + Int32(1)]))
end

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

# tolerance for rays exactly on grid lines
_tie_tolerance(N, ::Type{T}) where T = T(4 * N * eps(T))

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
    _fast_ray(hin, hout, s, c, radius)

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
@inline function _fast_ray(hin::T, hout::T, s::T, c::T, radius::T) where T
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


# ---------------------------------------------------------------------------------------------
# absorption
# `_attenuate` converts the length within the lower and the upper pixel of a slab into weights.
# `τb` is the end of the slab. `up` indicates whether the ray first crosses the lower pixel.
# As in the reference implementation, the attenuation is evaluated where the ray leaves the pixel.

struct FastNoAbsorption end
struct FastConstantAbsorption{T}
    μ::T
end
# an absorption array is stored as Tuple (μ, μ_transposed) of packed arrays.
# Select the one where the rays are marching along the second dimension
@inline _select(a, first_dominant) = a
@inline _select(a::Tuple, first_dominant) = first_dominant ? a[2] : a[1]

@inline _initial_intensity(a, ::Val{K}, ::Type{T}) where {K, T} = nothing
@inline _initial_intensity(a::Union{AbstractArray, FastSlice}, ::Val{K}, ::Type{T}) where {K, T} = ntuple(_ -> one(T), Val(K))

@inline _attenuate(::FastNoAbsorption, I, o, τb, wlo, whi, ℓ, up, K) = wlo, whi, I

@inline function _attenuate(a::FastConstantAbsorption, I, o, τb, wlo, whi, ℓ, up, K)
    m = a.μ * ℓ
    Eb = exp(-m * τb)
    Em = Eb * exp(m * ifelse(up, whi, wlo))
    return ifelse(up, wlo * Em, wlo * Eb), ifelse(up, whi * Eb, whi * Em), I
end

@inline function _attenuate(μ::Union{AbstractArray, FastSlice}, I, o, τb, wlo::T, whi::T, ℓ, up, K) where T
    μlo, μhi = _load_two(μ, o, K)
    flo = @inline map(μ -> exp(-μ * wlo * ℓ), μlo)
    fhi = @inline map(μ -> exp(-μ * whi * ℓ), μhi)
    Iend = @inline map((I, a, b) -> I * a * b, I, flo, fhi)
    Imid = @inline map((I, a, b) -> I * ifelse(up, a, b), I, flo, fhi)
    Wlo = @inline map((Im, Ie) -> wlo * ifelse(up, Im, Ie), Imid, Iend)
    Whi = @inline map((Im, Ie) -> whi * ifelse(up, Ie, Im), Imid, Iend)
    return Wlo, Whi, Iend
end


# ---------------------------------------------------------------------------------------------
# ray marching, used for the projection and the ray driven backprojection
# `op(state, o, wlo, whi)` handles the pixels at the linear indices `o` and `o + 1`.

# slab which is only partially crossed by the ray
@inline function _fast_partial_slab(op::F, state, I, absorption, row, q::T, g, ℓ, τa, τb, K) where {F, T}
    qa, qb = muladd(g, τa, q), muladd(g, τb, q)
    qlo, qhi = min(qa, qb), max(qa, qb)
    cell = floor(qlo)
    length = max(zero(T), τb - τa)
    # part of the ray above the grid line
    above = qhi - cell - one(T)
    whi = above > 0 ? min(length, above / abs(g)) : zero(T)
    o = row + unsafe_trunc(Int32, cell)
    wlo, whi, I = _attenuate(absorption, I, o, τb, length - whi, whi, ℓ, g ≥ 0, K)
    return op(state, o, wlo, whi), I
end

# slab which is completely crossed
@inline function _fast_full_slab(op::F, state, I, absorption, row, k::T, φ, q, g, ginv, bias, ℓ, K) where {F, T}
    i, f = _nearest(muladd(k, g, q))
    whi = max(zero(T), muladd(f, ginv, bias))
    o = row + i
    wlo, whi, I = _attenuate(absorption, I, o, φ + k + one(T), one(T) - whi, whi, ℓ, g ≥ 0, K)
    return op(state, o, wlo, whi), I
end

@inline function _fast_march(op::F, state, absorption, P::Int32, mid::T, tol, p, q, σ, g, ℓ, φ, τend, K) where {F, T}
    I = _initial_intensity(absorption, K, T)
    # The linear index of the pixel `j` in the current row is `row + j`.
    # The padding shifts all indices by one
    row = unsafe_trunc(Int32, floor(muladd(σ, φ / 2, p + mid))) * P + Int32(1)
    step = ifelse(σ > 0, P, -P)
    q += mid
    # deterministic result for rays which are exactly on a grid line
    q = ifelse(iszero(g), floor(q + tol) + T(0.5), q)

    state, I = _fast_partial_slab(op, state, I, absorption, row, q, g, ℓ, zero(T), min(φ, τend), K)
    τend > φ || return state

    n = floor(τend - φ)
    row += step
    # Lower end of the ray within the first full slab. Shifted by 1/2 to use `_nearest` instead of `floor`
    qlo = muladd(g, φ, q) + min(g, zero(T)) - T(0.5)
    # The weight of the upper pixel is `max(0, (f + 1/2 + abs(g) - 1) / abs(g))`
    ginv = ifelse(iszero(g), zero(T), inv(abs(g)))
    bias = ifelse(iszero(g), zero(T), one(T) - ginv / 2)

    k = zero(T)
    # unrolled to reduce the loop overhead
    while k + T(4) ≤ n
        Base.Cartesian.@nexprs 4 u -> begin
            state, I = _fast_full_slab(op, state, I, absorption, row, k, φ, qlo, g, ginv, bias, ℓ, K)
            row += step
            k += one(T)
        end
    end
    while k < n
        state, I = _fast_full_slab(op, state, I, absorption, row, k, φ, qlo, g, ginv, bias, ℓ, K)
        row += step
        k += one(T)
    end
    state, _ = _fast_partial_slab(op, state, I, absorption, row, q, g, ℓ, φ + n, max(φ + n, τend), K)
    return state
end

# accumulate along the ray
struct FastGather{K, A}
    img::A
    FastGather{K}(img::A) where {K, A} = new{K, A}(img)
end
@inline function (op::FastGather{K})(acc, o, wlo, whi) where K
    if K == 1 || wlo isa Tuple
        a, b = _load_two(op.img, o, Val(K))
        return _add_two(acc, wlo, a, whi, b)
    end
    acc = _add_one(acc, wlo, _load_first(op.img, o, Val(K)))
    # memory bandwidth is the bottleneck, avoid the load if possible
    if whi > 0
        acc = _add_one(acc, whi, _load_first(op.img, o + Int32(1), Val(K)))
    end
    return acc
end

# distribute the value along the ray
struct FastScatter{A, T}
    img::A
    value::T
end
@inline function (op::FastScatter)(state, o, wlo, whi)
    _scatter!(op.img, o, op.value * _scalar(wlo))
    _scatter!(op.img, o + Int32(1), op.value * _scalar(whi))
    return state
end
@inline function _scatter!(A::FastSlice, o, v)
    if !iszero(v)
        @inbounds Atomix.@atomic A.data[(o - Int32(1)) * A.n + A.k] += v
    end
    return nothing
end
@inline _scalar(w::Number) = w
@inline _scalar(w::Tuple{Any}) = w[1]


# ---------------------------------------------------------------------------------------------
# kernels

@inline _get_or_zero(A::AbstractArray{T}, i, j, k) where T =
    checkbounds(Bool, A, i, j, k) ? (@inbounds A[i, j, k]) : zero(T)

# copy K slices into the padded normal and transposed buffers
@kernel function fast_pack_image!(A, At, @Const(img), z₀, ::Val{K}) where K
    i, j = @index(Global, NTuple)
    if K == 1
        a = _get_or_zero(img, i - 1, j - 1, z₀ + 1)
        @inbounds A[i, j] = _pack((a, _get_or_zero(img, i, j - 1, z₀ + 1)))
        @inbounds At[j, i] = _pack((a, _get_or_zero(img, i - 1, j, z₀ + 1)))
    else
        a = _pack(ntuple(k -> _get_or_zero(img, i - 1, j - 1, z₀ + k), Val(K)))
        @inbounds A[i, j] = a
        @inbounds At[j, i] = a
    end
end

# all scalars which are required for the rays
struct FastRayParameters{T}
    mid::T
    radius::T
    tol::T
    P::Int32
end

@kernel function fast_radon_kernel!(sinogram::AbstractArray{T}, @Const(A), @Const(At), absorption,
                                    @Const(weights), @Const(in_height), @Const(out_height), @Const(angles),
                                    params, z₀, ::Val{K}) where {T, K}
    i, iangle = @index(Global, NTuple)
    @inbounds s, c = _sincos_snapped(angles[iangle])
    @inbounds first_dominant, p, q, σ, g, ℓ, φ, τend = 
        _fast_ray(in_height[i], out_height[i], s, c, params.radius)

    # march along the second dimension of the arrays
    img = first_dominant ? At : A
    acc = _fast_march(FastGather{K}(img), _zeros(Val(K), T), _select(absorption, first_dominant), 
                      params.P, params.mid, params.tol, p, q, σ, g, ℓ, φ, τend, Val(K))

    @inbounds w = weights[i] * ℓ
    Base.Cartesian.@nexprs 4 k -> begin
        if k ≤ K && z₀ + k ≤ size(sinogram, 3)
            @inbounds sinogram[i, iangle, z₀ + k] = w * acc[min(k, K)]
        end
    end
end

# The slices are the first dimension of the buffers. Neighbouring work items access different addresses of the same 
# cache line, which is the best case for atomic operations
@kernel function fast_scatter_kernel!(A::AbstractArray{T}, At, @Const(sinogram), absorption,
                                      @Const(weights), @Const(in_height), @Const(out_height), @Const(angles),
                                      params, z₀) where T
    k, i, iangle = @index(Global, NTuple)
    @inbounds s, c = _sincos_snapped(angles[iangle])
    @inbounds first_dominant, p, q, σ, g, ℓ, φ, τend = 
        _fast_ray(in_height[i], out_height[i], s, c, params.radius)

    @inbounds value = weights[i] * ℓ * sinogram[i, iangle, z₀ + k]
    n = size(A, 1) % Int32
    img = FastSlice(first_dominant ? At : A, k % Int32, n)
    _fast_march(FastScatter(img, value), nothing, _select_slice(absorption, first_dominant, k % Int32, n), 
                params.P, params.mid, params.tol, p, q, σ, g, ℓ, φ, τend, Val(1))
end

@inline _select_slice(a, first_dominant, k, n) = a
@inline _select_slice(a::Tuple, first_dominant, k, n) = FastSlice(first_dominant ? a[2] : a[1], k, n)

@kernel function fast_pack_slices!(A, At, @Const(img), z₀)
    k, i, j = @index(Global, NTuple)
    a = _get_or_zero(img, i - 1, j - 1, z₀ + k)
    @inbounds A[k, i, j] = a
    @inbounds At[k, j, i] = a
end

@kernel function fast_merge_kernel!(img, @Const(A), @Const(At), z₀)
    i, j, k = @index(Global, NTuple)
    @inbounds img[i, j, z₀ + k] = A[k, i + 1, j + 1] + At[k, j + 1, i + 1]
end


# ---------------------------------------------------------------------------------------------
# pixel driven backprojection

# constants for each angle. `v = -s * x + c * y` is the detector coordinate of a pixel
struct FastAngle{T}
    # fractional index of the detector: dx * x + dy * y + d₀
    dx::T
    dy::T
    d₀::T
    # The intersection length is `Lmax * clamp(a - b * abs(Δindex), 0, 1)`
    a::T
    b::T
    # only required for absorption and at the border
    s::T
    c::T
    Lmax::T
    s⁻¹::T
    c⁻¹::T
    # half of the length of a ray in a pixel, if it would be only limited by the horizontal or vertical edges
    hs::T
    hc::T
end

# Vectorized loads are important. If fields are not needed, the compiler removes the loads
@inline function _load_angle(table, i)
    @inbounds begin
        dx, dy, a, b = _unpack(table[1][i])
        d₀ = table[2][i]
        s, c, Lmax, _ = _unpack(table[3][i])
        s⁻¹, c⁻¹, hs, hc = _unpack(table[4][i])
    end
    return FastAngle(dx, dy, d₀, a, b, s, c, Lmax, s⁻¹, c⁻¹, hs, hc)
end

function _allocate_angles(prototype::AbstractArray{T}, n) where T
    packed() = similar(prototype, Packed{4, T}, (n,))
    return packed(), similar(prototype, T, (n,)), packed(), packed()
end

@kernel function fast_angles_kernel!(table, @Const(angles::AbstractArray{T}), h₀, Δ, tol) where T
    i = @index(Global)
    @inbounds s, c = _sincos_snapped(angles[i])
    Lmax = min(inv(abs(s)), inv(abs(c)))
    # if the ray is parallel to an axis, the trapezoid is a rectangle. Rays exactly on a grid line belong to 
    # the pixel with the higher index: shift the ray by a small tolerance and limit the slope of the trapezoid
    shift = iszero(s) ? -c * tol : iszero(c) ? s * tol : zero(T)
    slope = min(inv(abs(s * c)), 2 / tol) / Lmax
    @inbounds begin
        table[1][i] = _pack((-s / Δ, c / Δ, (abs(s) + abs(c)) / 2 * slope, abs(Δ) * slope))
        table[2][i] = (shift - h₀) / Δ
        table[3][i] = _pack((s, c, Lmax, zero(T)))
        table[4][i] = _pack((iszero(s) ? zero(T) : inv(s), iszero(c) ? zero(T) : inv(c), 
                             inv(abs(s)) / 2, inv(abs(c)) / 2))
    end
end

# number of zeros which are padded on each side of the detector
const FAST_DETECTOR_PADDING = 2

@kernel function fast_pack_sinogram!(S, @Const(sinogram::AbstractArray{T}), @Const(weights), @Const(table), 
                                     z₀, ::Val{K}) where {T, K}
    i, iangle = @index(Global, NTuple)
    j = i - FAST_DETECTOR_PADDING
    n = size(sinogram, 1)
    L = _load_angle(table, iangle).Lmax
    if K == 1
        a = 1 ≤ j ≤ n ? (@inbounds L * weights[j] * sinogram[j, iangle, z₀ + 1]) : zero(T)
        b = 0 ≤ j < n ? (@inbounds L * weights[j + 1] * sinogram[j + 1, iangle, z₀ + 1]) : zero(T)
        @inbounds S[i, iangle] = _pack((a, b))
    else
        w = 1 ≤ j ≤ n ? (@inbounds L * weights[j]) : zero(T)
        @inbounds S[i, iangle] = _pack(ntuple(k -> w * _get_or_zero(sinogram, j, iangle, z₀ + k), Val(K)))
    end
end

struct FastPixelParameters{T, M}
    center::T
    radius::T
    h₀::T
    Δ::T
    n::Int32
    # constant absorption or nothing
    μ::M
end

@inline _clamp01(x::T) where T = min(one(T), max(zero(T), x))

# Position along the ray (relative to the pixel center) where the ray leaves the pixel, and where it enters.
# `d` is the distance of the ray to the center. The ray is marching in the direction of -(c, s)
@inline function _pixel_exit_entrance(d, ang)
    ux = d * ang.s * ang.c⁻¹
    uy = -d * ang.c * ang.s⁻¹
    return max(ux - ang.hc, uy - ang.hs), min(ux + ang.hc, uy + ang.hs)
end

# Weights are relative to `Lmax`. `δ` is the signed distance (in index units) of the ray to the pixel center 
@inline _pixel_weight(ang, δ) = _clamp01(muladd(-ang.b, abs(δ), ang.a))

# weight for a pixel completely within the circle
@inline _pixel_weight(::Nothing, par, ang, δ, uc, xstart) = _pixel_weight(ang, δ)
@inline function _pixel_weight(μ::Number, par, ang, δ, uc, xstart)
    ulo, _ = _pixel_exit_entrance(δ * par.Δ, ang)
    return _pixel_weight(ang, δ) * exp(-μ * (xstart - uc - ulo))
end

@inline _load_xstart(::Nothing, i) = nothing, nothing
@inline _load_xstart(xstart, i) = @inbounds _unpack(xstart[i])

# `t` is the detector position of the pixel in index units, `uc` the position along the ray.
# At most two rays intersect the pixel
@inline function _pixel_step(acc::NTuple{K, T}, S, xstart, par, ang, row, t, uc, ::Val{2}) where {K, T}
    # outside of the detector only the padded zeros are accessed
    i, f = _nearest(min(max(t - T(0.5), T(-1.5)), T(par.n) - T(0.5)))
    xa, xb = _load_xstart(xstart, i + Int32(1 + FAST_DETECTOR_PADDING))
    wa = _pixel_weight(par.μ, par, ang, -(f + T(0.5)), uc, xa)
    wb = _pixel_weight(par.μ, par, ang, T(0.5) - f, uc, xb)
    a, b = _load_two(S, row + i, Val(K))
    return _add_two(acc, wa, a, wb, b)
end

# densely sampled detector, `R` rays need to be considered
@inline function _pixel_step(acc::NTuple{K, T}, S, xstart, par, ang, row, t, uc, ::Val{R}) where {K, T, R}
    # position of the first ray
    j₀ = ceil(t - ang.a / ang.b)
    for r in 0:R-1
        j = j₀ + T(r)
        if zero(T) ≤ j < T(par.n)
            i = unsafe_trunc(Int32, j)
            xa, _ = _load_xstart(xstart, i + Int32(1 + FAST_DETECTOR_PADDING))
            w = _pixel_weight(par.μ, par, ang, j - t, uc, xa)
            acc = _add_one(acc, w, _load_first(S, row + i, Val(K)))
        end
    end
    return acc
end

@inline function _pixel_block_step(acc::NTuple{KY}, S, xstart, par, ang, row, x::T, y, R) where {KY, T}
    t = muladd(x, ang.dx, muladd(y, ang.dy, ang.d₀))
    uc = muladd(ang.c, x, ang.s * y)
    return @inline ntuple(Val(KY)) do k
        @inline
        @inbounds _pixel_step(acc[k], S, xstart, par, ang, row, muladd(T(k - 1), ang.dy, t), muladd(T(k - 1), ang.s, uc), R)
    end
end

# all rays are traversing the full pixel. sqrt(1/2) is the distance from the center to the corner
@inline _is_inner_pixel(x::T, y::T, radius::T) where T = x^2 + y^2 < max(zero(T), radius - T(0.7072))^2
# no ray reaches the pixel
@inline _is_outer_pixel(x::T, y::T, radius::T) where T = x^2 + y^2 > (radius + T(0.5) + T(0.7072))^2

# KY pixels are handled by one work item to share the constants of the angles 
@kernel function fast_pixel_kernel!(img::AbstractArray{T}, @Const(S), table, xstart, par, angle₀::Int32, 
                                    angle₁::Int32, z₀, ::Val{K}, ::Val{KY}, ::Val{R}) where {T, K, KY, R}
    ix, iy = @index(Global, NTuple)
    x = T(ix) - par.center
    y = T((iy - 1) * KY + 1) - par.center

    acc = ntuple(_ -> _zeros(Val(K), T), Val(KY))
    # the center of the image is at y = 0
    y_closest = clamp(zero(T), y, y + T(KY - 1))
    if _is_inner_pixel(x, y_closest, par.radius)
        stride = size(S, 1) % Int32
        row = (angle₀ - Int32(1)) * stride + Int32(1 + FAST_DETECTOR_PADDING)
        for iangle in angle₀:angle₁
            ang = _load_angle(table, iangle)
            acc = _pixel_block_step(acc, S, xstart, par, ang, row, x, y, Val(R))
            row += stride
        end
    end

    Base.Cartesian.@nexprs 4 ky -> begin
        j_ky = (iy - 1) * KY + ky
        if ky ≤ KY && j_ky ≤ size(img, 2)
            inner_ky = _is_inner_pixel(x, y + T(ky - 1), par.radius)
            Base.Cartesian.@nexprs 4 k -> begin
                if k ≤ K && z₀ + k ≤ size(img, 3)
                    @inbounds v = ifelse(inner_ky, acc[min(ky, KY)][min(k, K)], zero(T))
                    if angle₀ == 1
                        @inbounds img[ix, j_ky, z₀ + k] = v
                    else
                        @inbounds img[ix, j_ky, z₀ + k] += v
                    end
                end
            end
        end
    end
end

# weight for a pixel where rays can start or end. `h` is the detector position of the ray
@inline function _border_pixel_weight(par, ang, δ::T, h, x, y, uc) where T
    w = _pixel_weight(ang, δ)
    xgoal = sqrt(max(zero(T), par.radius^2 - h^2))
    xstart = xgoal + T(0.5)
    ulo, uhi = _pixel_exit_entrance(δ * par.Δ, ang)
    ulo += uc
    uhi += uc
    # The point where the ray leaves the pixel has to be within the circle. One coordinate is exactly on the grid
    xexit, yexit = ang.c * ulo - ang.s * h, ang.s * ulo + ang.c * h
    xface, yface = x - copysign(T(0.5), ang.c), y - copysign(T(0.5), ang.s)
    on_xface = iszero(ang.s) || (!iszero(ang.c) && abs(xexit - xface) ≤ abs(yexit - yface))
    xexit, yexit = ifelse(on_xface, xface, xexit), ifelse(on_xface, yexit, yface)
    inside = xexit^2 + yexit^2 ≤ (par.radius + T(0.5))^2
    valid = w > 0 && inside && uhi > -xgoal && ulo < xstart
    w = ifelse(uhi > xstart, (xstart - ulo) / ang.Lmax, w)
    E = isnothing(par.μ) ? one(T) : exp(-par.μ * (xstart - ulo))
    return ifelse(valid, w * E, zero(T))
end

# There are only a few pixels at the border but they are more expensive. A separate kernel avoids divergence
@kernel function fast_border_kernel!(img::AbstractArray{T}, @Const(S), @Const(pixels), table, par, 
                                     n_angles::Int32, z₀, ::Val{K}, ::Val{R}) where {T, K, R}
    @inbounds ix, iy = pixels[@index(Global)]
    x = T(ix) - par.center
    y = T(iy) - par.center
    acc = _zeros(Val(K), T)
    stride = size(S, 1) % Int32
    row = Int32(1 + FAST_DETECTOR_PADDING)
    for iangle in Int32(1):n_angles
        ang = _load_angle(table, iangle)
        t = muladd(x, ang.dx, muladd(y, ang.dy, ang.d₀))
        uc = muladd(ang.c, x, ang.s * y)
        j₀ = R == 2 ? floor(t) : ceil(t - ang.a / ang.b)
        for r in 0:R-1
            j = j₀ + T(r)
            if zero(T) ≤ j < T(par.n)
                w = _border_pixel_weight(par, ang, j - t, muladd(j, par.Δ, par.h₀), x, y, uc)
                acc = _add_one(acc, w, _load_first(S, row + unsafe_trunc(Int32, j), Val(K)))
            end
        end
        row += stride
    end
    Base.Cartesian.@nexprs 4 k -> begin
        if k ≤ K && z₀ + k ≤ size(img, 3)
            @inbounds img[ix, iy, z₀ + k] = acc[min(k, K)]
        end
    end
end


# ---------------------------------------------------------------------------------------------
# host functions

# CPU arrays or ranges to an array on the correct device
function _to_device(prototype::AbstractArray{T}, x) where T
    y = similar(prototype, T, (length(x),))
    y .= typeof(y)(x)
    return y
end

_check_fast_absorption(μ, N, Nz) = nothing
function _check_fast_absorption(μ::AbstractArray, N, Nz)
    if (size(μ, 1), size(μ, 2), size(μ, 3)) != (N, N, Nz)
        throw(DimensionMismatch("size of μ is $(size(μ)) but has to match the size of the image $((N, N, Nz))"))
    end
end

_fast_ray_parameters(N, ::Type{T}) where T = 
    FastRayParameters{T}(T(N ÷ 2 + 1 + 1 // 2), T((N - 1) ÷ 2), _tie_tolerance(N, T), Int32(N + 2))

_fast_heights(prototype, geometry::RadonParallelCircle) = (h = _to_device(prototype, geometry.in_height); (h, h))
_fast_heights(prototype, geometry::RadonFlexibleCircle) = 
    (_to_device(prototype, geometry.in_height), _to_device(prototype, geometry.out_height))

# buffers for the absorption, are filled for each batch of slices
_fast_absorption(prototype, μ::Nothing, N, K) = FastNoAbsorption()
_fast_absorption(prototype::AbstractArray{T}, μ::Number, N, K) where T = FastConstantAbsorption(T(μ))
function _fast_absorption(prototype::AbstractArray{T}, μ::AbstractArray, N, K) where T
    buffer() = similar(prototype, _packed_type(K, T), (N + 2, N + 2))
    return (buffer(), buffer())
end

_fast_pack_absorption!(backend, absorption, μ, z₀, K) = nothing
function _fast_pack_absorption!(backend, absorption::Tuple, μ, z₀, K)
    fast_pack_image!(backend)(absorption..., μ, z₀, K, ndrange=size(absorption[1]))
    return nothing
end

"""
    _radon_fast(img, angles, geometry, μ)

Internal method for `radon(...; fast=true)`.
"""
function _radon_fast(img::AbstractArray{T, 3}, angles_T::AbstractVector, 
                     geometry::Union{RadonParallelCircle, RadonFlexibleCircle}, μ) where {T <: AbstractFloat}
    N, Nz = size(img, 1), size(img, 3)
    @assert N == size(img, 2) "Arrays has to be quadratically shaped"
    @assert N == geometry.N
    _check_fast_absorption(μ, N, Nz)

    angles = _to_device(img, angles_T)
    weights = _to_device(img, geometry.weights)
    in_height, out_height = _fast_heights(img, geometry)
    @assert length(in_height) == length(out_height) == length(weights)

    K = Nz == 1 ? Val(1) : Val(FAST_NZ)
    backend = KernelAbstractions.get_backend(img)
    params = _fast_ray_parameters(N, T)
    A = similar(img, _packed_type(K, T), (N + 2, N + 2))
    At = similar(A)
    absorption = _fast_absorption(img, μ, N, K)
    μ3 = μ isa AbstractArray ? reshape(μ, (N, N, Nz)) : μ
    sinogram = similar(img, (length(in_height), length(angles), Nz))

    pack! = fast_pack_image!(backend)
    kernel! = fast_radon_kernel!(backend, _fast_workgroupsize(backend))
    for z₀ in 0:_value(K):Nz-1
        pack!(A, At, img, z₀, K, ndrange=size(A))
        _fast_pack_absorption!(backend, absorption, μ3, z₀, K)
        kernel!(sinogram, A, At, absorption, weights, in_height, out_height, angles, params, z₀, K,
                ndrange=(size(sinogram, 1), size(sinogram, 2)))
    end
    KernelAbstractions.synchronize(backend)
    return sinogram
end

_value(::Val{K}) where K = K

"""
    _backproject_fast(sinogram, angles, geometry, μ)

Internal method for `backproject(...; fast=true)`.
"""
function _backproject_fast(sinogram::AbstractArray{T, 3}, angles_T::AbstractVector,
                           geometry::Union{RadonParallelCircle, RadonFlexibleCircle}, μ) where {T <: AbstractFloat}
    @assert size(sinogram, 2) == length(angles_T) "size of angles does not match sinogram size"
    @assert size(sinogram, 1) == length(geometry.in_height)
    if geometry isa RadonFlexibleCircle
        @assert size(sinogram, 1) == length(geometry.out_height)
    end
    _check_fast_absorption(μ, geometry.N, size(sinogram, 3))
    angles = _to_device(sinogram, angles_T)
    weights = _to_device(sinogram, geometry.weights)
    @assert size(sinogram, 1) == length(weights)

    spacing = μ isa AbstractArray ? nothing : _equal_spacing(geometry, T)
    isnothing(spacing) || return _backproject_pixels(sinogram, angles, weights, geometry, μ, spacing...)
    if !(μ isa AbstractArray) && _prefer_pixels(KernelAbstractions.get_backend(sinogram), size(sinogram, 1), geometry.N, size(sinogram, 3))
        reversed = _ray_order(geometry)
        isnothing(reversed) || return _backproject_pixels_flexible(sinogram, angles, weights, geometry, μ, reversed)
    end
    return _backproject_rays(sinogram, angles, weights, geometry, μ)
end

# Returns first height and the spacing of parallel, equidistant rays. Otherwise nothing.
_equal_spacing(geometry, ::Type{T}) where T = nothing
function _equal_spacing(geometry::RadonParallelCircle, ::Type{T}) where T
    h = geometry.in_height isa AbstractRange ? geometry.in_height : Array(geometry.in_height)
    length(h) == 1 && return T(only(h)), one(T)
    h₀, Δ = first(h), (last(h) - first(h)) / (length(h) - 1)
    # with a very high sampling, the ray driven method is more suitable
    abs(Δ) < 1 // 64 && return nothing
    tol = 4 * geometry.N * eps(T)
    if !(h isa AbstractRange) && !all(i -> abs(h[i] - (h₀ + (i - 1) * Δ)) ≤ tol, eachindex(h))
        return nothing
    end
    return T(h₀), T(Δ)
end

# indices of all pixels which are neither inner nor outer ones, sorted along the border
function _border_pixels(par, N)
    T = typeof(par.radius)
    pixels = NTuple{2, Int32}[]
    # left and right half
    for (first_ix, last_ix, step) in ((1, N ÷ 2 + 1, 1), (N, N ÷ 2 + 2, -1))
        for iy in 1:N
            y = T(iy) - par.center
            # skip most of the outer pixels
            half_width = ceil(Int, sqrt(max(zero(T), (par.radius + 2)^2 - y^2)))
            start = step == 1 ? max(first_ix, N ÷ 2 + 1 - half_width) : min(first_ix, N ÷ 2 + 1 + half_width)
            for ix in start:step:last_ix
                x = T(ix) - par.center
                _is_inner_pixel(x, y, par.radius) && break
                _is_outer_pixel(x, y, par.radius) || push!(pixels, (ix, iy))
            end
        end
    end
    return pixels
end

function _backproject_pixels(sinogram::AbstractArray{T, 3}, angles, weights, geometry, μ, h₀, Δ) where T
    N, Nz = geometry.N, size(sinogram, 3)
    n, n_angles = size(sinogram, 1), size(sinogram, 2)
    backend = KernelAbstractions.get_backend(sinogram)
    img = similar(sinogram, (N, N, Nz))
    n_angles == 0 && return fill!(img, 0)

    table = _allocate_angles(sinogram, n_angles)
    fast_angles_kernel!(backend)(table, angles, h₀, Δ, _tie_tolerance(N, T), ndrange=n_angles)

    radius = T((N - 1) ÷ 2)
    if isnothing(μ)
        μ_T, xstart = nothing, nothing
    else
        # start position of each ray and of the next one, padded in the same way as the sinogram
        position(i) = sqrt(max(zero(T), radius^2 - (h₀ + (i - 1) * Δ)^2)) + T(0.5)
        table_xstart = [_pack((position(i), position(i + 1))) for i in (1:n+2*FAST_DETECTOR_PADDING) .- FAST_DETECTOR_PADDING]
        μ_T, xstart = T(μ), copyto!(similar(sinogram, Packed{2, T}, size(table_xstart)), table_xstart)
    end
    par = FastPixelParameters(T(N ÷ 2 + 1), radius, h₀, Δ, Int32(n), μ_T)
    border = _border_pixels(par, N)
    pixels = copyto!(similar(sinogram, eltype(border), size(border)), border)

    K = Nz == 1 ? Val(1) : Val(FAST_NZ)
    KY = Nz == 1 ? Val(4) : Val(2)
    # number of rays which can intersect a pixel
    R = abs(Δ) ≥ 1 ? Val(2) : Val(floor(Int, sqrt(2) / abs(Δ)) + 2)
    S = similar(sinogram, _packed_type(K, T), (n + 2 * FAST_DETECTOR_PADDING, n_angles))

    pack! = fast_pack_sinogram!(backend)
    kernel! = fast_pixel_kernel!(backend, _fast_workgroupsize(backend))
    border_kernel! = fast_border_kernel!(backend, 64)
    for z₀ in 0:_value(K):Nz-1
        pack!(S, sinogram, weights, table, z₀, K, ndrange=size(S))
        for angle₀ in 1:FAST_NANGLES:n_angles
            angle₁ = min(n_angles, angle₀ + FAST_NANGLES - 1)
            kernel!(img, S, table, xstart, par, Int32(angle₀), Int32(angle₁), z₀, K, KY, R, 
                    ndrange=(N, cld(N, _value(KY))))
        end
        border_kernel!(img, S, pixels, table, par, Int32(n_angles), z₀, K, R, ndrange=length(pixels))
    end
    KernelAbstractions.synchronize(backend)
    return img
end

function _backproject_rays(sinogram::AbstractArray{T, 3}, angles, weights, geometry, μ) where T
    N, Nz = geometry.N, size(sinogram, 3)
    in_height, out_height = _fast_heights(sinogram, geometry)
    backend = KernelAbstractions.get_backend(sinogram)
    params = _fast_ray_parameters(N, T)

    img = similar(sinogram, (N, N, Nz))
    K = min(Nz, FAST_NZ_SCATTER)
    buffer() = similar(sinogram, T, (K, N + 2, N + 2))
    A, At = buffer(), buffer()
    absorption = μ isa AbstractArray ? (buffer(), buffer()) : _fast_absorption(sinogram, μ, N, Val(1))
    μ3 = μ isa AbstractArray ? reshape(μ, (N, N, Nz)) : μ

    kernel! = fast_scatter_kernel!(backend, K == 1 ? (1, _fast_workgroupsize(backend)...) : (32, 8, 1))
    for z₀ in 0:K:Nz-1
        fill!(A, 0)
        fill!(At, 0)
        if μ isa AbstractArray
            fast_pack_slices!(backend)(absorption..., μ3, z₀, ndrange=size(A))
        end
        k = min(K, Nz - z₀)
        kernel!(A, At, sinogram, absorption, weights, in_height, out_height, angles, params, z₀,
                ndrange=(k, size(sinogram, 1), size(sinogram, 2)))
        fast_merge_kernel!(backend)(img, A, At, z₀, ndrange=(N, N, k))
    end
    KernelAbstractions.synchronize(backend)
    return img
end

# the operators are linear with real coefficients. Integers can't represent coordinates or results
for f in (:_radon_fast, :_backproject_fast)
    @eval function $f(x::AbstractArray{<:Complex, 3}, angles::AbstractVector, 
                      geometry::Union{RadonParallelCircle, RadonFlexibleCircle}, μ)
        return complex.($f(real.(x), angles, geometry, μ), $f(imag.(x), angles, geometry, μ))
    end
    @eval function $f(x::AbstractArray{<:Integer, 3}, angles::AbstractVector, 
                      geometry::Union{RadonParallelCircle, RadonFlexibleCircle}, μ)
        return $f(float.(x), angles, geometry, μ)
    end
end


# define adjoint rules
function ChainRulesCore.rrule(::typeof(_radon_fast), array::AbstractArray, angles, geometry, μ) 
    res = _radon_fast(array, angles, geometry, μ)
    function pb_radon_fast(ȳ)
        ad = _backproject_fast(unthunk(ȳ), angles, geometry, μ)
        return NoTangent(), ad, NoTangent(), NoTangent(), NoTangent()
    end
    return res, pb_radon_fast 
end

function ChainRulesCore.rrule(::typeof(_backproject_fast), array::AbstractArray, angles, geometry, μ) 
    res = _backproject_fast(array, angles, geometry, μ)
    function pb_backproject_fast(ȳ)
        ad = _radon_fast(unthunk(ȳ), angles, geometry, μ)
        return NoTangent(), ad, NoTangent(), NoTangent(), NoTangent()
    end
    return res, pb_backproject_fast 
end
