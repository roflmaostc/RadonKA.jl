# Rays which are not perpendicular to the rotational axis, e.g. cone beams.
#
# * `radon` follows each ray through the volume in slabs of unit length along its dominant axis, as in `rays.jl`. In a slab, a ray touches 
#   at most two pixels along each of the other axes. Usually a ray stays in the same slice for several slabs. In between, the steps 
#   are the same as for an image, so they are shared with `rays.jl`.
# * `backproject` does the same with atomic operations. This works for all rays, but it is slow on a GPU.
# * If the rays are the product of positions along the height and equally spaced positions along z (all common cone beams), `backproject` loops
#   over the voxels instead, see the second part of this file. The result is the same.
#
# The volume is copied into a padded buffer twice, and in the second copy the first two dimensions are transposed.

struct ConeParameters{T}
    # The points of the rays are given at this distance from the rotational axis. All voxels are closer
    distance::T
    # edges of the volume, relative to the center voxel
    lo::NTuple{3, T}
    hi::NTuple{3, T}
    # center of rotation relative to the center voxel
    shift::NTuple{3, T}
    # index of the center voxel, shifted by 1/2. See `RayParameters`
    mid::NTuple{3, T}
    size::NTuple{3, Int32}
    padded_size::NTuple{3, Int}
    tol::T
end

_padded_size(sz) = sz .+ 3
function _cone_parameters(geometry::RadonFlexibleCone, ::Type{T}) where T
    center = round.(Int, geometry.center)
    return ConeParameters{T}(_cone_distance(geometry), 0.5 .- center, geometry.size .+ 0.5 .- center, geometry.center .- center, 
                             center .+ 1 // 2, geometry.size, _padded_size(geometry.size), T(4 * maximum(geometry.size) * eps(T)))
end
# slightly larger, therefore no voxel is close to this distance
_cone_distance(geometry) = ceil(_corner_distance(geometry.size[1:2], geometry.center[1:2])) + 4

_as_matrix(x::Number) = fill(x, 1, 1)
_as_matrix(x::AbstractArray) = reshape(Array(x), size(x, 1), size(x, 2))

# Extrapolate the points of the rays to the distance which is used by the kernels. Always Float64 because the points can be far away
function _cone_points(geometry::RadonFlexibleCone)
    d, (din, dout) = _cone_distance(geometry), geometry.distance
    pairs = map(geometry.in_points, geometry.out_points) do a, b
        a, b = Float64.(_as_matrix(a)), Float64.(_as_matrix(b))
        slope = (a .- b) ./ (din + dout)
        return a .+ (d - din) .* slope, b .- (d - dout) .* slope
    end
    return (pairs[1]..., pairs[2]...)
end

_matrix_to_device(prototype::AbstractArray{T}, x) where T = copyto!(similar(prototype, T, size(x)), T.(x))
# in_height, out_height, in_z, out_z and the weights
_cone_inputs(prototype, geometry) = 
    map(x -> _matrix_to_device(prototype, x), (_cone_points(geometry)..., _as_matrix(geometry.weights)))

# the points and weights can have the size 1 along each dimension
@inline _broadcast_index(A, i, k) = @inbounds A[min(i, size(A, 1)), min(k, size(A, 2))]

# order of the axes: dominant one, contiguous one in memory, last one
@inline _permute_axes(x, axis) = axis == 1 ? (x[1], x[2], x[3]) : axis == 2 ? (x[2], x[1], x[3]) : (x[3], x[1], x[2])

# interval in which the coordinate `p + g * τ` is within the volume
@inline function _inside(p::T, g, lo, hi, tol) where T
    # rays exactly on a grid line belong to the voxel with the higher index
    iszero(g) && return ifelse(lo ≤ p + tol && p + tol < hi, (T(-Inf), T(Inf)), (T(Inf), T(-Inf)))
    # `min` and `max` of the results are slower on a GPU
    a, b = ifelse(g > 0, lo, hi), ifelse(g > 0, hi, lo)
    return (a - p) / g, (b - p) / g
end

# See `_ray`. `r` is the third coordinate, with the slope `h`
@inline function _cone_ray(par::ConeParameters{T}, inputs, i, k, s::T, c::T) where T
    hin, hout, zin, zout = map(x -> _broadcast_index(x, i, k), inputs)
    d = par.distance
    position = (c * d - s * hin, s * d + c * hin, zin) .+ par.shift
    direction = (-2 * c * d + s * (hin - hout), -2 * s * d - c * (hin - hout), zout - zin)
    dx, dy, dz = map(abs, direction)
    axis = dz > max(dx, dy) ? Int32(3) : dx ≥ dy ? Int32(1) : Int32(2)
    (p, q, r), (dp, dq, dr) = _permute_axes(position, axis), _permute_axes(direction, axis)
    lo, hi = _permute_axes(par.lo, axis), _permute_axes(par.hi, axis)
    σ = ifelse(dp > 0, one(T), -one(T))
    g, h = dq / abs(dp), dr / abs(dp)

    (pa, pb), (qa, qb), (ra, rb) = _inside(p, σ, lo[1], hi[1], par.tol), _inside(q, g, lo[2], hi[2], par.tol), _inside(r, h, lo[3], hi[3], par.tol)
    τa, τb = max(pa, qa, ra), min(pb, qb, rb)
    hits = τa < τb
    # At the entrance, one of the coordinates is exactly at the edge of the volume
    p = pa ≥ τa ? ifelse(σ > 0, lo[1], hi[1]) : muladd(σ, τa, p)
    q = qa ≥ τa ? ifelse(g > 0, lo[2], hi[2]) : muladd(g, τa, q)
    r = ra ≥ τa ? ifelse(h > 0, lo[3], hi[3]) : muladd(h, τa, r)
    pgrid = p * σ + T(0.5)
    φ = floor(pgrid) + one(T) - pgrid
    return hits, axis, p, q, r, σ, g, h, sqrt(one(T) + g^2 + h^2), φ, τb - τa
end

# A ray changes along each minor axis at most once from one voxel to the next one. Returns the position within the slab, 
# and both voxels in the order of the ray
@inline _ordered(up, i, wlo, whi) = up ? (wlo, i, i + Int32(1)) : (whi, i + Int32(1), i)

@inline function _partial_crossing(q::T, g, ginv, τa, τb) where T
    qa, qb = muladd(g, τa, q), muladd(g, τb, q)
    cell = floor(min(qa, qb))
    length = max(zero(T), τb - τa)
    whi = min(length, max(zero(T), (max(qa, qb) - cell - one(T)) * ginv))
    return _ordered(g ≥ 0, unsafe_trunc(Int32, cell), length - whi, whi)
end
@inline function _full_crossing(k::T, q, g, ginv, bias) where T
    i, f = _nearest(muladd(k, g, q))
    whi = max(zero(T), muladd(f, ginv, bias))
    return _ordered(g ≥ 0, i, one(T) - whi, whi)
end

# the part of a ray within a single voxel
@inline _attenuate_voxel(::NoAbsorption, I, row, i, w) = w, I
@inline function _attenuate_voxel(a::RayAbsorption, I, row, i, w)
    I *= exp(-a.m * w)
    return w * I, I
end
@inline function _attenuate_voxel(a::ArrayAbsorption, I, row, i, w)
    I = (I[1] * exp(-(@inbounds a.μ.data[row + i]) * w * a.ℓ),)
    return w * I[1], I
end
@inline _voxel(op::Gather, state, row, i, w) = (muladd(w, @inbounds(op.img.data[row + i]), state[1]),)
@inline _voxel(op::Scatter, state, row, i, w) = (_scatter!(op.img, row, i, op.value * w); state)

@inline function _cone_segment(op::F, state, I, absorption, row, i, w) where F
    w > 0 || return state, I
    w, I = _attenuate_voxel(absorption, I, row, i, w)
    return _voxel(op, state, row, i, w), I
end

# A slab with at most three voxels. `R` is the distance in memory along the last axis
@inline function _cone_slab(op::F, state, I, absorption, row, R, (tq, q₁, q₂), (tr, r₁, r₂), length) where F
    q_first = tq < tr
    t₁, t₂ = min(tq, tr), max(tq, tr)
    state, I = _cone_segment(op, state, I, absorption, row + r₁ * R, q₁, t₁)
    state, I = _cone_segment(op, state, I, absorption, row + ifelse(q_first, r₁, r₂) * R, ifelse(q_first, q₂, q₁), t₂ - t₁)
    return _cone_segment(op, state, I, absorption, row + r₂ * R, q₂, length - t₂)
end

# A full slab in which the ray stays in the same slice
@inline _cone_full_slab(op::F, state, I, absorption, row, k, q, g, ginv, bias) where F = 
    _full_slab(op, state, I, absorption, row, k, q, g, ginv, bias, Val(1))
@inline function _cone_full_slab(op::Gather{1}, state, I, ::NoAbsorption, row, k::T, q, g, ginv, bias) where T
    i, f = _nearest(muladd(k, g, q))
    whi = @fastmath max(zero(T), muladd(f, ginv, bias))
    # the order of both pixels does not matter
    (a,), (b,) = _load_two(op.img, row, i, Val(1))
    return (muladd(whi, b - a, state[1] + a),), I
end

# See `_march`. `row₀` is the begin of the volume in memory. `P` and `R` are the distances along the dominant and the last axis
@inline function _cone_march(op::F, state, I₀, absorption, row₀::Int, P::Int, R::Int, band, par, axis, p::T, q, r, σ, g, h, ℓ, φ, τend) where {F, T}
    absorption = _prepare(absorption, ℓ)
    midp, midq, midr = _permute_axes(par.mid, axis)
    slab₀ = _first_slab(p + midp, σ, φ)
    n = τend > φ ? floor(τend - φ) : -one(T)
    first, last = band .- _marching_index(slab₀, σ, par.size[axis])
    (last ≥ 0 && T(first) ≤ n + one(T)) || return state
    first = max(first, Int32(0))
    I = _start_intensity(absorption, I₀, max(zero(T), φ + T(first) - one(T)))

    row = (slab₀ + ifelse(σ > 0, first, -first)) * P + row₀
    step = ifelse(σ > 0, P, -P)
    q, r = q + midq, r + midr
    q = ifelse(iszero(g), floor(q + par.tol) + T(0.5), q)
    r = ifelse(iszero(h), floor(r + par.tol) + T(0.5), r)
    ginv, hinv = ifelse(iszero(g), zero(T), inv(abs(g))), ifelse(iszero(h), zero(T), inv(abs(h)))

    if first == 0
        τ = min(φ, τend)
        state, I = _cone_slab(op, state, I, absorption, row, R, _partial_crossing(q, g, ginv, zero(T), τ), 
                              _partial_crossing(r, h, hinv, zero(T), τ), τ)
        row += step
    end
    # lower end within the first full slab, shifted by 1/2. See `_march`
    qlo, rlo = muladd(g, φ, q) + min(g, zero(T)) - T(0.5), muladd(h, φ, r) + min(h, zero(T)) - T(0.5)
    gbias, hbias = ifelse(iszero(g), zero(T), one(T) - ginv / 2), ifelse(iszero(h), zero(T), one(T) - hinv / 2)
    k = T(max(first - Int32(1), Int32(0)))
    k_end = min(n, T(last))
    while k < k_end
        state, I = _cone_slab(op, state, I, absorption, row, R, _full_crossing(k, qlo, g, ginv, gbias), 
                              _full_crossing(k, rlo, h, hinv, hbias), one(T))
        row += step
        k += one(T)

        # number of slabs until the ray reaches the next voxel along the last axis
        lo = muladd(k, h, rlo) + T(0.5)
        hi = lo - h
        distance = ifelse(h > 0, floor(lo) + one(T) - lo, hi - ceil(hi) + one(T))
        k_next = iszero(h) ? k_end : min(k_end, k + max(zero(T), floor(distance * hinv)))
        # all of them are the same as for an image
        slice = unsafe_trunc(Int32, floor(muladd(abs(h), T(0.5), lo))) * R
        while k + T(4) ≤ k_next
            Base.Cartesian.@nexprs 4 u -> begin
                state, I = _cone_full_slab(op, state, I, absorption, row + slice, k, qlo, g, ginv, gbias)
                row += step
                k += one(T)
            end
        end
        while k < k_next
            state, I = _cone_full_slab(op, state, I, absorption, row + slice, k, qlo, g, ginv, gbias)
            row += step
            k += one(T)
        end
    end
    if zero(T) ≤ n < T(last)
        τ = max(φ + n, τend)
        state, I = _cone_slab(op, state, I, absorption, row, R, _partial_crossing(q, g, ginv, φ + n, τ), 
                              _partial_crossing(r, h, hinv, φ + n, τ), τ - (φ + n))
    end
    return state
end

# Both copies of the volume share the same buffer because kernels for SPIR-V (OpenCL, oneAPI) cannot select one of two arrays.
# Returns the begin of the copy, and the distances in memory along the dominant and the last axis
@inline function _cone_layout(par, axis)
    N₁, N₂, N₃ = par.padded_size
    N₁₂ = N₁ * N₂
    N = ifelse(axis == 1, N₂, N₁)
    return ifelse(axis == 1, N₁₂ * N₃, 0) + 1, ifelse(axis == 3, N₁₂, N), ifelse(axis == 3, N, N₁₂)
end
@inline _buffer_slice(a) = a
@inline _buffer_slice(a::AbstractVector) = BufferSlice(a)

# 32 consecutive work items of a GPU execute the same instruction. If they handle 16 rays of 2 angles, more of them 
# change the slice at the same time. See `_tiled_index`
@inline _cone_index(I, ::Val{false}) = I
@inline function _cone_index((i, iangle, k), ::Val{true})
    x, y = (i - 1) % Int32, (iangle - 1) % Int32
    lane, warp = x & Int32(31), y & Int32(7)
    return (x - lane) + ((warp & Int32(1)) << 4) + (lane & Int32(15)) + Int32(1), (y - (warp & Int32(1))) + (lane >> 4) + Int32(1), k
end
_cone_groups(backend, (n, n_angles, m)) = (32, 8), Val(true), (32 * cld(n, 32), 8 * cld(n_angles, 8), m)
_cone_groups(backend::KernelAbstractions.CPU, sz) = (32, 8), Val(false), sz

@kernel function radon_cone_kernel!(sinogram::AbstractArray{T}, @Const(volume), absorption, inputs, @Const(weights), @Const(angles), 
                                    par, band, is_first::Bool, is_last::Bool, tiled) where T
    i, iangle, k = _cone_index(@index(Global, NTuple), tiled)
    # the ndrange can be larger than the sinogram, see `_cone_groups`
    if i ≤ size(sinogram, 1) && iangle ≤ size(sinogram, 2)
        @inbounds s, c = _sincos_snapped(angles[iangle])
        hits, axis, p, q, r, σ, g, h, ℓ, φ, τend = _cone_ray(par, inputs, i, k, s, c)
        state = (is_first ? zero(T) : (@inbounds sinogram[i, iangle, k]),)
        if hits
            μ = _buffer_slice(absorption)
            state = _cone_march(Gather{1}(BufferSlice(volume)), state, _initial_intensity(μ, Val(1), T), μ, _cone_layout(par, axis)..., band, par, axis, 
                                p, q, r, σ, g, h, ℓ, φ, τend)
        end
        @inbounds sinogram[i, iangle, k] = is_last ? state[1] * ℓ * _broadcast_index(weights, i, k) : state[1]
    end
end

@kernel function scatter_cone_kernel!(volume::AbstractArray{T}, @Const(sinogram), absorption, inputs, @Const(weights), @Const(angles), 
                                      par, tiled) where T
    i, iangle, k = _cone_index(@index(Global, NTuple), tiled)
    if i ≤ size(sinogram, 1) && iangle ≤ size(sinogram, 2)
        @inbounds s, c = _sincos_snapped(angles[iangle])
        hits, axis, p, q, r, σ, g, h, ℓ, φ, τend = _cone_ray(par, inputs, i, k, s, c)
        if hits
            @inbounds value = sinogram[i, iangle, k] * ℓ * _broadcast_index(weights, i, k)
            μ = _buffer_slice(absorption)
            _cone_march(Scatter(BufferSlice(volume), value), nothing, _initial_intensity(μ, Val(1), T), μ, _cone_layout(par, axis)..., FULL_IMAGE, par, axis, 
                        p, q, r, σ, g, h, ℓ, φ, τend)
        end
    end
end

@kernel function pack_volume_kernel!(volume, @Const(img), (N₁, N₂, N₃))
    i, j, k = @index(Global, NTuple)
    slice = (k - 1) * N₁ * N₂
    @inbounds value = _get_or_zero(img, i - 1, j - 1, k - 1)
    @inbounds volume[slice + (j - 1) * N₁ + i] = value
    @inbounds volume[N₁ * N₂ * N₃ + slice + (i - 1) * N₂ + j] = value
end
@kernel function merge_volume_kernel!(img, @Const(volume), (N₁, N₂, N₃))
    i, j, k = @index(Global, NTuple)
    slice = k * N₁ * N₂
    @inbounds img[i, j, k] = volume[slice + j * N₁ + i + 1] + volume[N₁ * N₂ * N₃ + slice + i * N₂ + j + 1]
end

_volume_buffer(prototype::AbstractArray{T}, sz) where T = similar(prototype, T, (2 * prod(_padded_size(sz)),))
function _pack_volume(img)
    volume = _volume_buffer(img, size(img))
    sz = _padded_size(size(img))
    pack_volume_kernel!(KernelAbstractions.get_backend(img))(volume, img, sz, ndrange=sz)
    return volume
end
_cone_absorption(img, μ) = _absorption(img, μ)
_cone_absorption(img, μ::AbstractArray) = _pack_volume(μ)

# The memory below a ray is larger than the cache of a GPU for large volumes, see `BAND_SIZE`
_cone_band_size(sz, μ) = prod(sz) > 5 * 10^7 ? BAND_SIZE : maximum(sz)
# the intensity is not stored
_cone_band_size(sz, μ::AbstractArray) = maximum(sz)

function _radon_cone!(sinogram, img::AbstractArray{T, 3}, angles, geometry, μ, band_size=_cone_band_size(size(img), μ)) where T
    backend = KernelAbstractions.get_backend(img)
    inputs..., weights = _cone_inputs(img, geometry)
    par = _cone_parameters(geometry, T)
    volume = _pack_volume(img)
    absorption = _cone_absorption(img, μ)
    groupsize, tiled, ndrange = _cone_groups(backend, size(sinogram))
    kernel! = radon_cone_kernel!(backend, groupsize)
    for (band, is_first, is_last) in _bands(maximum(size(img)), band_size)
        kernel!(sinogram, volume, absorption, inputs, weights, angles, par, band, is_first, is_last, tiled; ndrange)
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

function _backproject_cone_rays!(img, sinogram::AbstractArray{T, 3}, angles, geometry, μ) where T
    backend = KernelAbstractions.get_backend(sinogram)
    inputs..., weights = _cone_inputs(sinogram, geometry)
    par = _cone_parameters(geometry, T)
    volume = fill!(_volume_buffer(sinogram, geometry.size), 0)
    absorption = _cone_absorption(sinogram, μ)
    groupsize, tiled, ndrange = _cone_groups(backend, size(sinogram))
    scatter_cone_kernel!(backend, groupsize)(volume, sinogram, absorption, inputs, weights, angles, par, tiled; ndrange)
    merge_volume_kernel!(backend)(img, volume, _padded_size(size(img)), ndrange=size(img))
    KernelAbstractions.synchronize(backend)
    return nothing
end


# ---------------------------------------------------------------------------------------------
# Voxel driven backprojection for regular cone beams
#
# Seen from the rotational axis, all rays of a column of the detector are in the same vertical plane. So the path within the first two 
# dimensions is the same as for a fan beam, and it is calculated as in `pixels_flexible.jl`: a ray crosses the pixel (x, y) between two positions 
# `u` of the rotated coordinate system. The height of the ray k is linear in `u` and k.
#
# For all voxels above this pixel, we need the sum of all rays which are below each boundary between two voxels: 
# `cumulative` stores the sum of the rays 0:k-1. Only the rays which cross the boundary within the pixel have to be considered explicitly.
# Therefore, the time does not depend on the number of rays per voxel along z.

# number of voxels along z which are processed at once, and the number of angles
const CONE_MAX_COLUMN = 32
const CONE_ANGLES = 16
# with more rays which cross a boundary, the rays are followed instead
const CONE_MAX_CROSSINGS = 7

# Height of the ray k = 0:m-1 at the position u: a₀ + a₁ * u + (b₀ + b₁ * u) * k
struct ConeColumns{T, HORIZONTAL}
    a₀::T
    a₁::T
    b₀::T
    b₁::T
    # the slope is `slope₀ + b₁ * (k - k₀)`. It is exactly 0 for horizontal rays, which require additional
    # instructions if they are at a boundary between two voxels (`HORIZONTAL`)
    slope₀::T
    k₀::T
    max_slope::T
    # number of rays
    m::Int32
    tol::T
end

# Sum of all rays below a boundary. `t` is the (fractional) index of the ray which crosses the boundary at the center of the interval.
# At most `C` rays cross the boundary somewhere else within the interval of the length `w` 
@inline function _rays_below(cumulative, column, stride, z::ConeColumns{T}, t::T, spacing, w, ::Val{C}) where {T, C}
    # the first and the last ray can cross the boundary too, if `t` is slightly outside of the detector
    t_inside = @fastmath min(max(t, zero(T)), T(z.m))
    i, f = _nearest(t_inside)
    k = t_inside - f
    @inbounds total, value = _unpack(cumulative[column + i * stride])
    if C == 1
        return muladd(_fraction_below(z, k, t - k, spacing, w), value, total)
    end
    # start with the first ray which might cross the boundary
    k₀ = k - T(C ÷ 2)
    @inbounds total, _ = _unpack(cumulative[column + max(i - Int32(C ÷ 2), Int32(0)) * stride])
    for c in 0:C-1
        kc = k₀ + T(c)
        if zero(T) ≤ kc < T(z.m)
            @inbounds _, value = _unpack(cumulative[column + (i + Int32(c - C ÷ 2)) * stride])
            total = muladd(_fraction_below(z, kc, t - kc, spacing, w), value, total)
        end
    end
    return total
end
# fraction of the interval where the ray k is below the boundary. `Δ` is `t - k`
@inline function _fraction_below(z::ConeColumns{T, false}, k, Δ, spacing, w) where T
    # the difference to `k₀` is only 0 if the ray is never close to a boundary, and then the result is either 0 or 1
    return @fastmath min(max(muladd(spacing * Δ, inv(w * abs((k - z.k₀) * z.b₁)), T(0.5)), zero(T)), one(T))
end
@inline function _fraction_below(z::ConeColumns{T, true}, k, Δ, spacing, w) where T
    slope = abs(muladd(z.b₁, k - z.k₀, z.slope₀))
    # a horizontal ray exactly at the boundary belongs to the voxel with the higher index
    height = muladd(spacing, Δ, ifelse(iszero(slope), -z.tol, zero(T)))
    return @fastmath min(max(muladd(height, inv(max(w * slope, T(1f-20))), T(0.5)), zero(T)), one(T))
end

# Adds the ray `column` to K voxels, the first one starts at the height `z₀`. `u` is the center of the interval, and `w` its length
@generated function _add_column(acc::NTuple{K, T}, cumulative, column, stride, z::ConeColumns{T}, z₀::T, u::T, w::T, crossing) where {K, T}
    boundaries = [Symbol(:below_, j) for j in 0:K]
    code = [:($(boundaries[j + 1]) = _rays_below(cumulative, column, stride, z, muladd($(T(j)), spacing⁻¹, t), spacing, w, crossing)) for j in 0:K]
    sums = [:(muladd(w, $(boundaries[j + 1]) - $(boundaries[j]), acc[$j])) for j in 1:K]
    return quote
        $(Expr(:meta, :inline))
        spacing = muladd(z.b₁, u, z.b₀)
        spacing⁻¹ = @fastmath inv(spacing)
        t = (z₀ - muladd(z.a₁, u, z.a₀)) * spacing⁻¹
        $(code...)
        return $(Expr(:tuple, sums...))
    end
end

# Calls `store(k, total, value)` with the sum of the rays 0:k-1 and the value of the ray k
@inline function _cumulate(store::F, sinogram::AbstractArray{T}, weights, limits, z, i, iangle) where {F, T}
    total, correction = zero(T), zero(T)
    if i ≤ size(sinogram, 1) && iangle ≤ size(sinogram, 2)
        @inbounds ℓ = _unpack(limits[i])[3]
        for k in 1:Int(z.m)
            slope = muladd(z.b₁, T(k - 1) - z.k₀, z.slope₀)
            @inbounds value = sinogram[i, iangle, k] * _broadcast_index(weights, i, k) * sqrt(ℓ^2 + slope^2)
            store(k, total, value)
            # Kahan summation
            x = value - correction
            next = total + x
            correction = (next - total) - x
            total = next
        end
    end
    store(Int(z.m) + 1, total, zero(T))
    return nothing
end

# Search the next ray which hits the pixel at (u, v). Returns the length `w` and the center of the interval, `w` is 0 if there is none.
# `cell`, `i`, `n`, and `more` describe the remaining candidates, see `_decode_rays`
@inline function _next_ray(lookup, lines, par, (s, c), (u, v), cell, i, n, more)
    w, center, ray = zero(u), zero(u), Int32(0)
    while iszero(w)
        if n == 0
            more || break
            cell += par.m * par.m
            @inbounds i, pairs, more = _decode_rays(lookup[cell])
            n = Int32(2) * pairs
        end
        @inbounds A, B, _, _ = _unpack(lines[i])
        e = muladd(B, u, A) - v
        p, q = muladd(-s, B, c), muladd(c, B, s)
        w, p⁻¹, q⁻¹ = _flexible_length(e, p, q, par.tol)
        if w > 0
            wexit, wentrance = _flexible_exit_entrance(e, p⁻¹, q⁻¹, s, c, par.tol)
            center, ray = u + (wexit + wentrance) / 2, i
        end
        i += Int32(1)
        n -= Int32(1)
    end
    return w, center, ray, cell, i, n, more
end
# Usually at most one ray crosses a boundary between two voxels
@inline _single_crossing(z, u, w, crossing) = crossing === Val(1) || w * z.max_slope ≤ muladd(z.b₁, u, z.b₀)

@kernel function cone_cumulative_kernel!(cumulative, @Const(sinogram), @Const(weights), @Const(limits), z, angle₀)
    i, a = @index(Global, NTuple)
    _cumulate(sinogram, weights, limits, z, i, angle₀ + a) do k, total, value
        @inbounds cumulative[i, k, a] = _pack((total, value))
    end
end

@kernel function cone_columns_kernel!(img::AbstractArray{T}, @Const(cumulative), @Const(table), @Const(lookup), @Const(lines), 
                                      par, z, center_z, angle₀, n_angles, ::Val{K}, crossing, tiled) where {T, K}
    I = @index(Global, NTuple)
    ix, iy = _tiled_index(I, tiled)
    iz = I[3]
    if ix ≤ size(img, 1) && iy ≤ size(img, 2)
        x, y = T(ix) - par.center[1], T(iy) - par.center[2]
        z₀ = T((iz - 1) * K) + T(0.5) - center_z
        acc = _zeros(Val(K), T)
        stride = size(cumulative, 1) % Int32
        # each angle starts with the ray 0
        offset = Int32(0)
        for a in Int32(1):n_angles
            @inbounds s, c = _unpack(table[angle₀ + a])
            u, v = muladd(c, x, s * y), muladd(-s, x, c * y)
            cell = _lookup_cell(par.m, u, v)
            @inbounds i, pairs, more = _decode_rays(lookup[cell])
            n = Int32(2) * pairs
            while true
                # On a GPU, 32 pixels wait for each other after this search
                w, center, ray, cell, i, n, more = _next_ray(lookup, lines, par, (s, c), (u, v), cell, i, n, more)
                iszero(w) && break
                if _single_crossing(z, center, w, crossing)
                    acc = _add_column(acc, cumulative, offset + ray, stride, z, z₀, center, w, Val(1))
                else
                    acc = _add_column(acc, cumulative, offset + ray, stride, z, z₀, center, w, crossing)
                end
            end
            offset += stride * size(cumulative, 2) % Int32
        end
        Base.Cartesian.@nexprs 32 k -> begin
            j_k = (iz - 1) * K + k
            if k ≤ K && j_k ≤ size(img, 3)
                @inbounds img[ix, iy, j_k] = angle₀ == 0 ? acc[min(k, K)] : img[ix, iy, j_k] + acc[min(k, K)]
            end
        end
    end
end

# The same for the CPU: One loop over the full column with vector instructions instead of `_add_column`. 
# There, all rays k are next to each other in memory
@kernel function cone_cumulative_cpu_kernel!(cumulative, @Const(sinogram), @Const(weights), @Const(limits), z, angle₀)
    i, a = @index(Global, NTuple)
    _cumulate(sinogram, weights, limits, z, i, angle₀ + a) do k, total, value
        @inbounds cumulative[1, k, i, a] = total
        @inbounds cumulative[2, k, i, a] = value
    end
end

# Loops which read `cumulative` are not always vectorized. Therefore, they are separated from the calculation of the indices and fractions
@inline function _add_column_cpu!(buffers, indices, iy, cumulative, ray, a, z::ConeColumns{T}, z₀, u, w, Nz, ::Val{C}) where {T, C}
    spacing = muladd(z.b₁, u, z.b₀)
    spacing⁻¹ = inv(spacing)
    t₀ = (z₀ - muladd(z.a₁, u, z.a₀)) * spacing⁻¹
    N = Nz + Int32(1)
    # the same as `_rays_below` for a single ray
    @inbounds @simd ivdep for j in Int32(1):N
        t = muladd(T(j - Int32(1)), spacing⁻¹, t₀)
        t_inside = @fastmath min(max(t, zero(T)), T(z.m))
        i, f = _nearest(t_inside)
        k = t_inside - f
        indices[j, iy] = i + Int32(1)
        buffers[j, 3, iy] = _fraction_below(z, k, t - k, spacing, w)
    end
    @inbounds @simd ivdep for j in Int32(1):N
        i = indices[j, iy]
        buffers[j, 2, iy] = muladd(buffers[j, 3, iy], cumulative[2, i, ray, a], cumulative[1, i, ray, a])
    end
    # Other rays which cross the boundary. The previous ones are already included in the sum
    for shift in Int32(-(C ÷ 2)):Int32(C ÷ 2)
        shift == 0 && continue
        included = shift < 0 ? one(T) : zero(T)
        @inbounds @simd ivdep for j in Int32(1):N
            t = muladd(T(j - Int32(1)), spacing⁻¹, t₀)
            k = T(indices[j, iy] - Int32(1) + shift)
            buffers[j, 3, iy] = ifelse(zero(T) ≤ k < T(z.m), _fraction_below(z, k, t - k, spacing, w) - included, zero(T))
        end
        @inbounds @simd ivdep for j in Int32(1):N
            i = min(max(indices[j, iy] + shift, Int32(1)), z.m)
            buffers[j, 2, iy] = muladd(buffers[j, 3, iy], cumulative[2, i, ray, a], buffers[j, 2, iy])
        end
    end
    @inbounds @simd ivdep for j in Int32(1):Nz
        buffers[j, 1, iy] = muladd(w, buffers[j + Int32(1), 2, iy] - buffers[j, 2, iy], buffers[j, 1, iy])
    end
    return nothing
end

@kernel function cone_columns_cpu_kernel!(img::AbstractArray{T}, buffers, indices, @Const(cumulative), @Const(table), @Const(lookup), 
                                          @Const(lines), par, z, center_z, angle₀, n_angles, crossing) where T
    iy = @index(Global)
    Nz = size(img, 3) % Int32
    @inbounds for ix in axes(img, 1)
        for j in 1:Nz
            buffers[j, 1, iy] = zero(T)
        end
        x, y = T(ix) - par.center[1], T(iy) - par.center[2]
        for a in Int32(1):n_angles
            s, c = _unpack(table[angle₀ + a])
            u, v = muladd(c, x, s * y), muladd(-s, x, c * y)
            cell = _lookup_cell(par.m, u, v)
            i, pairs, more = _decode_rays(lookup[cell])
            n = Int32(2) * pairs
            while true
                w, center, ray, cell, i, n, more = _next_ray(lookup, lines, par, (s, c), (u, v), cell, i, n, more)
                iszero(w) && break
                if _single_crossing(z, center, w, crossing)
                    _add_column_cpu!(buffers, indices, iy, cumulative, ray, a, z, T(0.5) - center_z, center, w, Nz, Val(1))
                else
                    _add_column_cpu!(buffers, indices, iy, cumulative, ray, a, z, T(0.5) - center_z, center, w, Nz, crossing)
                end
            end
        end
        for j in 1:Nz
            img[ix, iy, j] = angle₀ == 0 ? buffers[j, 1, iy] : img[ix, iy, j] + buffers[j, 1, iy]
        end
    end
end

# Returns the parameters for the voxel driven method, or `nothing` if it does not support the geometry
function _cone_columns(geometry::RadonFlexibleCone, ::Type{T}) where T
    in_height, out_height, in_z, out_z = _cone_points(geometry)
    n, m = geometry.detector_size
    (size(in_height, 2) == size(out_height, 2) == 1 && size(in_z, 1) == size(out_z, 1) == 1) || return nothing
    n ≤ FLEXIBLE_MAX_RAYS || return nothing
    d = _cone_distance(geometry)
    in_z, out_z = (z -> length(z) == m ? vec(z) : fill(only(z), m)).((in_z, out_z))
    max_slope, tol = maximum(abs, in_z .- out_z) / 2d, _cone_tolerance(geometry, T)
    if m == 1
        slope = (in_z[1] - out_z[1]) / 2d
        return ConeColumns{T, true}((in_z[1] + out_z[1]) / 2, slope, 1, 0, slope, 0, max_slope, m, tol)
    end
    # equally spaced?
    spacing(z) = (last(z) - first(z)) / (m - 1)
    Δin, Δout = spacing(in_z), spacing(out_z)
    is_regular(z, Δ) = all(k -> abs(z[k] - (z[1] + (k - 1) * Δ)) ≤ tol, 1:m)
    is_regular(in_z, Δin) && is_regular(out_z, Δout) || return nothing
    a₀, a₁, b₀, b₁ = (in_z[1] + out_z[1]) / 2, (in_z[1] - out_z[1]) / 2d, (Δin + Δout) / 2, (Δin - Δout) / 2d
    # The rays must not cross each other within the volume, and their order along z is increasing. `u` is the largest distance of a voxel
    u = _corner_distance(geometry.size[1:2], geometry.center[1:2]) + 1
    b₀ - abs(b₁) * u > 1 // 64 || return nothing
    if abs(b₁) * m * d < eps(T)
        return ConeColumns{T, true}(a₀, a₁, b₀, 0, a₁, 0, max_slope, m, tol)
    end
    k₀ = -a₁ / b₁
    # Rounding errors would hide that a ray is horizontal
    abs(k₀ - round(k₀)) < 1e-6 && (k₀ = round(k₀))
    boundary = a₀ + b₀ * k₀ + geometry.center[3] + 0.5
    at_boundary = isinteger(k₀) && abs(boundary - round(boundary)) < 4 * tol
    return ConeColumns{T, at_boundary}(a₀, a₁, b₀, b₁, 0, k₀, max_slope, m, tol)
end
_cone_tolerance(geometry, ::Type{T}) where T = T(4 * maximum(geometry.size) * eps(T))

# Maximum number of rays which cross a boundary within one pixel, always odd
function _cone_crossings(geometry, z::ConeColumns)
    u = _corner_distance(geometry.size[1:2], geometry.center[1:2]) + 1
    # The maximum length of an interval is sqrt(2)
    return 2 * ceil(Int, max(0, (1.42 * z.max_slope / (z.b₀ - abs(z.b₁) * u) - 1) / 2)) + 1
end

# Returns `false` if the rays cross each other too often
function _backproject_cone_columns!(img, sinogram::AbstractArray{T, 3}, angles, geometry, z::ConeColumns{T}, 
                                    crossing=Val(_cone_crossings(geometry, z))) where T
    backend = KernelAbstractions.get_backend(sinogram)
    N₁, N₂, _ = geometry.size
    n, n_angles, _ = size(sinogram)
    # everything within the first two dimensions is the same as for a fan beam
    d = _cone_distance(geometry)
    in_height, out_height = map(x -> length(x) == n ? vec(x) : fill(only(x), n), _cone_points(geometry)[1:2]) 
    fan = RadonFlexibleRectangle((N₁, N₂), in_height, out_height; center=geometry.center[1:2], distance=d)
    m = 16 * cld(FLEXIBLE_CELLS * (ceil(Int, d) + 5) + 1, 8)
    par = FlexibleParameters(_center(fan, T), nothing, nothing, T(d), _tie_tolerance(fan, T), Int32(n), Int32(m), nothing)
    lines, limits = ntuple(_ -> _similar_packed(sinogram, Packed{4, T}, (n + 1,)), 2)
    flexible_rays_kernel!(backend)(lines, limits, _ray_heights(sinogram, fan)..., _region(fan, T), n, ndrange=n + 1)
    lookup = _flexible_lookup(lines, par)
    isnothing(lookup) && return false
    table = _similar_packed(sinogram, Packed{2, T}, (n_angles,))
    flexible_angles_kernel!(backend)(table, angles, ndrange=n_angles)
    weights = _matrix_to_device(sinogram, _as_matrix(geometry.weights))

    _cone_columns!(backend, img, sinogram, weights, limits, table, lookup, lines, par, z, T(geometry.center[3]), crossing)
    KernelAbstractions.synchronize(backend)
    return true
end

function _cone_columns!(backend, img, sinogram::AbstractArray{T}, weights, limits, table, lookup, lines, par, z, center_z, crossing) where T
    (N₁, N₂, Nz), (n, n_angles, m) = size(img), size(sinogram)
    cumulative = _similar_packed(sinogram, Packed{2, T}, (n + 1, m + 1, min(CONE_ANGLES, n_angles)))
    K = cld(Nz, cld(Nz, CONE_MAX_COLUMN))
    groupsize, tiled, ndrange = _pixel_groups(backend, N₁, N₂)
    for angle₀ in 0:CONE_ANGLES:n_angles-1
        cone_cumulative_kernel!(backend)(cumulative, sinogram, weights, limits, z, angle₀, ndrange=(n + 1, size(cumulative, 3)))
        cone_columns_kernel!(backend, groupsize)(img, cumulative, table, lookup, lines, par, z, center_z, angle₀, Int32(min(CONE_ANGLES, n_angles - angle₀)), 
                                                 Val(K), crossing, tiled, ndrange=(ndrange..., cld(Nz, K)))
    end
    return nothing
end

function _cone_columns!(backend::KernelAbstractions.CPU, img, sinogram::AbstractArray{T}, weights, limits, table, lookup, lines, par, z, 
                        center_z, crossing) where T
    (_, N₂, Nz), (n, n_angles, m) = size(img), size(sinogram)
    cumulative = similar(sinogram, T, (2, m + 1, n + 1, min(CONE_ANGLES, n_angles)))
    # for each work item: the column of the image, the sum of the rays below each boundary, and the fractions
    buffers, indices = similar(sinogram, T, (Nz + 1, 3, N₂)), similar(sinogram, Int32, (Nz + 1, N₂))
    for angle₀ in 0:CONE_ANGLES:n_angles-1
        cone_cumulative_cpu_kernel!(backend)(cumulative, sinogram, weights, limits, z, angle₀, ndrange=(n + 1, size(cumulative, 4)))
        cone_columns_cpu_kernel!(backend, 1)(img, buffers, indices, cumulative, table, lookup, lines, par, z, center_z, angle₀, 
                                             Int32(min(CONE_ANGLES, n_angles - angle₀)), crossing, ndrange=N₂)
    end
    return nothing
end


# ---------------------------------------------------------------------------------------------
# selection of the method

function _check_cone(sinogram, img, angles, geometry, μ)
    size(img) == geometry.size || throw(DimensionMismatch("size of the volume is $(size(img)) but the geometry has the size $(geometry.size)"))
    sz = _sinogram_size(geometry, length(angles), size(img, 3))
    size(sinogram) == sz || throw(DimensionMismatch("size of the sinogram is $(size(sinogram)) but has to be $sz"))
    _check_μ_size(μ, size(img)...)
    return nothing
end

function _radon!(sinogram::AbstractArray{T, 3}, img::AbstractArray{T, 3}, angles::AbstractVector, 
                 geometry::RadonFlexibleCone, μ) where {T <: Union{Float32, Float64}}
    _check_cone(sinogram, img, angles, geometry, μ)
    isempty(sinogram) || _radon_cone!(sinogram, img, _to_device(img, angles), geometry, _convert_μ(μ, size(img), T))
    return nothing
end

function _backproject!(img::AbstractArray{T, 3}, sinogram::AbstractArray{T, 3}, angles::AbstractVector, 
                       geometry::RadonFlexibleCone, μ) where {T <: Union{Float32, Float64}}
    _check_cone(sinogram, img, angles, geometry, μ)
    if isempty(sinogram)
        fill!(img, 0)
        return nothing
    end
    angles = _to_device(sinogram, angles)
    columns = isnothing(μ) ? _cone_columns(geometry, T) : nothing
    if !isnothing(columns) && _cone_crossings(geometry, columns) ≤ CONE_MAX_CROSSINGS && 
       _backproject_cone_columns!(img, sinogram, angles, geometry, columns)
        return nothing
    end
    _backproject_cone_rays!(img, sinogram, angles, geometry, _convert_μ(μ, size(img), T))
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Simple implementation for all other number types. It is also the reference for the tests

# calls `f(I, w)` for each voxel I with the weight w
function _follow_cone_ray(f::F, geometry, start, stop, μ) where F
    T = eltype(start)
    direction = stop .- start
    ℓ = sqrt(sum(abs2, direction))
    lo, hi = zero.(start) .+ 1 // 2, geometry.size .+ one(T) / 2
    τa, τb = zero(T), one(T)
    for d in 1:3
        if iszero(direction[d])
            lo[d] ≤ start[d] < hi[d] || return nothing
        else
            a, b = minmax((lo[d] - start[d]) / direction[d], (hi[d] - start[d]) / direction[d])
            τa, τb = max(τa, a), min(τb, b)
        end
    end
    τa < τb || return nothing
    # all intersections with the grid
    τs = [τa, τb]
    for d in 1:3
        iszero(direction[d]) && continue
        for k in 1:geometry.size[d]-1
            τ = (k + one(T) / 2 - start[d]) / direction[d]
            τa < τ < τb && push!(τs, τ)
        end
    end
    sort!(τs)
    I = one(T)
    for (τ₁, τ₂) in zip(τs[1:end-1], τs[2:end])
        voxel = clamp.(floor.(Int, start .+ (τ₁ + τ₂) / 2 .* direction .+ one(T) / 2), 1, geometry.size)
        w = (τ₂ - τ₁) * ℓ
        if !isnothing(μ)
            I *= exp(-w * (μ isa Number ? μ : μ[voxel...]))
        end
        f(CartesianIndex(voxel), w * I)
    end
    return nothing
end

function _cone_reference(f::F, ::Type{T}, angles, geometry, μ) where {F, T}
    points = map(x -> T.(x), _cone_points(geometry))
    weights = _as_matrix(geometry.weights)
    d, center = T(_cone_distance(geometry)), T.(geometry.center)
    for (iangle, angle) in enumerate(angles), k in 1:geometry.detector_size[2], i in 1:geometry.detector_size[1]
        s, c = _sincos_snapped(T(angle))
        hin, hout, zin, zout = map(x -> _broadcast_index(x, i, k), points)
        start, stop = (c * d - s * hin, s * d + c * hin, zin) .+ center, (-c * d - s * hout, -s * d + c * hout, zout) .+ center
        weight = _broadcast_index(weights, i, k)
        _follow_cone_ray((I, w) -> f(CartesianIndex(i, iangle, k), I, w * weight), geometry, start, stop, μ)
    end
    return nothing
end

function _radon_reference(img::AbstractArray{T, 3}, angles::AbstractVector, geometry::RadonFlexibleCone, μ) where T
    img_cpu, μ_cpu = Array(img), μ isa AbstractArray ? reshape(Array(μ), size(img)) : μ
    sinogram = zeros(T, _sinogram_size(geometry, length(angles), size(img, 3)))
    _check_cone(sinogram, img_cpu, angles, geometry, μ_cpu)
    _cone_reference((I, J, w) -> sinogram[I] += w * img_cpu[J], T, Array(angles), geometry, μ_cpu)
    return copyto!(similar(img, size(sinogram)), sinogram)
end

function _backproject_reference(sinogram::AbstractArray{T, 3}, angles::AbstractVector, geometry::RadonFlexibleCone, μ) where T
    sinogram_cpu, μ_cpu = Array(sinogram), μ isa AbstractArray ? reshape(Array(μ), geometry.size) : μ
    img = zeros(T, geometry.size)
    _check_cone(sinogram_cpu, img, angles, geometry, μ_cpu)
    _cone_reference((I, J, w) -> img[J] += w * sinogram_cpu[I], T, Array(angles), geometry, μ_cpu)
    return copyto!(similar(sinogram, size(img)), img)
end
