# Pixel driven backprojection for rays which are not parallel or not equally spaced.
#
# Seen from the detector, the rays are the same for all angles. In this rotated coordinate system
# a ray is the line `v(u) = A + B * u` and it is marching in the direction of `-u`.
# If the heights are sorted at the entrance and at the exit, the rays do not cross each other
# within the circle. Therefore, the rays which intersect a pixel are contiguous.
# A lookup table in the rotated coordinate system stores the candidates for each position.

# cells of the lookup table per pixel
const FLEXIBLE_CELLS = 1

# pixel center to the corner
_half_diagonal(::Type{T}) where T = T(0.7072)

struct FlexibleParameters{T, R, M}
    center::NTuple{2, T}
    # radius of the circle, `nothing` if the full image is considered
    radius::R
    # The rays are defined and don't cross within this distance
    distance::T
    tol::T
    # number of rays
    n::Int32
    # size of the lookup table is (m, m)
    m::Int32
    # constant absorption or nothing
    μ::M
end

@inline _ray_limits(region::CircleRegion{T}, hin, hout) where T =
    sqrt(max(zero(T), region.radius^2 - hin^2)) + T(0.5), -sqrt(max(zero(T), region.radius^2 - hout^2))
@inline _ray_limits(region::RectangleRegion, hin, hout) = region.distance, -region.distance

# Returns A, B, and the positions `u` of the entrance and the goal
@inline function _flexible_ray(in_height::AbstractArray{T}, out_height, i, region, n, reversed) where T
    # padding, this ray never hits a pixel
    i > n && return T(Inf), zero(T), zero(T), zero(T)
    j = reversed ? n + 1 - i : i
    @inbounds hin, hout = in_height[j], out_height[j]
    ustart, ugoal = _ray_limits(region, hin, hout)
    B = (hin - hout) / (ustart - ugoal)
    return hin - B * ustart, B, ustart, ugoal
end

# `lines` stores A and B of the ray and of the next one, `limits` the entrance, goal and length per u
@kernel function flexible_rays_kernel!(lines, limits, @Const(in_height::AbstractArray{T}), @Const(out_height), 
                                       region, n, reversed) where T
    i = @index(Global)
    A, B, ustart, ugoal = _flexible_ray(in_height, out_height, i, region, n, reversed)
    A₂, B₂, _, _ = _flexible_ray(in_height, out_height, i + 1, region, n, reversed)
    @inbounds lines[i] = _pack((A, B, A₂, B₂))
    @inbounds limits[i] = _pack((ustart, ugoal, sqrt(one(T) + B^2), zero(T)))
end

# distance of the point to the ray with a sign
@inline function _signed_distance(lines, i, u::T, v::T) where T
    @inbounds A, B, _, _ = _unpack(lines[i])
    return (muladd(B, u, A) - v) / sqrt(one(T) + B^2)
end

# first ray above the point (u, v), which has to be within the circle
@inline function _search_ray(lines, n::Int32, u, v)
    lo, hi = Int32(1), n + Int32(1)
    while lo < hi
        mid = (lo + hi) ÷ Int32(2)
        if _signed_distance(lines, mid, u, v) ≥ 0
            hi = mid
        else
            lo = mid + Int32(1)
        end
    end
    return lo
end

# range of rays around the point with a smaller distance than `margin`
@inline function _candidate_rays(lines, n::Int32, u, v, margin)
    first_ray = _search_ray(lines, n, u, v)
    last_ray = first_ray - Int32(1)
    while first_ray > 1 && _signed_distance(lines, first_ray - Int32(1), u, v) ≥ -margin
        first_ray -= Int32(1)
    end
    while last_ray < n && _signed_distance(lines, last_ray + Int32(1), u, v) ≤ margin
        last_ray += Int32(1)
    end
    return first_ray, last_ray
end

# The candidates are processed in pairs. Store first ray (20 bits) and number of pairs (12 bits)
const FLEXIBLE_MAX_RAYS = 8000

@kernel function flexible_lookup_kernel!(lookup, @Const(lines), par::FlexibleParameters{T}) where T
    iu, iv = @index(Global, NTuple)
    offset = (par.m + 1) ÷ 2
    u, v = T(iu - offset) / FLEXIBLE_CELLS, T(iv - offset) / FLEXIBLE_CELLS
    distance = sqrt(u^2 + v^2)
    # the pixel center is somewhere in this cell, and the ray hits the pixel somewhere
    half_cell = _half_diagonal(T) / FLEXIBLE_CELLS
    margin = _half_diagonal(T) + half_cell + T(0.01)
    shrink = one(T)
    if distance > par.distance - half_cell - T(0.01)
        # Only relevant for the border. The order of the rays is only guaranteed within the circle, hence
        # use the closest point there. A ray extends at most by sqrt(2) out of the circle.
        shrink = min(one(T), par.distance / max(distance, T(0.5)))
        margin += T(1.5) + distance * (one(T) - shrink)
    end
    entry = zero(UInt32)
    # everything else does not touch the circle
    if distance ≤ par.distance + 3
        first_ray, last_ray = _candidate_rays(lines, par.n, u * shrink, v * shrink, margin)
        pairs = (last_ray - first_ray + Int32(2)) ÷ Int32(2)
        entry = (first_ray % UInt32) << 12 | (pairs % UInt32)
    end
    @inbounds lookup[iu, iv] = entry
end

# first candidate and number of pairs of candidates
@inline function _lookup_rays(lookup, m::Int32, u, v)
    iu, _ = _nearest(u * FLEXIBLE_CELLS)
    iv, _ = _nearest(v * FLEXIBLE_CELLS)
    offset = (m + Int32(1)) ÷ Int32(2)
    @inbounds entry = lookup[iu + offset + (iv + offset - Int32(1)) * m]
    return (entry >> 12) % Int32, (entry & 0x00000fff) % Int32
end

@inline function _flexible_value(sinogram::AbstractArray{T}, weights, limits, i, iangle, iz, n, reversed) where T
    i > n && return zero(T)
    j = reversed ? n + 1 - i : i
    return @inbounds weights[j] * _unpack(limits[i])[3] * _get_or_zero(sinogram, j, iangle, iz)
end

@kernel function flexible_pack_sinogram!(S, @Const(sinogram::AbstractArray{T}), @Const(weights), @Const(limits), 
                                         z₀, n, reversed, ::Val{K}) where {T, K}
    i, iangle = @index(Global, NTuple)
    if K == 1
        @inbounds S[i, iangle] = _pack((_flexible_value(sinogram, weights, limits, i, iangle, z₀ + 1, n, reversed), 
                                        _flexible_value(sinogram, weights, limits, i + 1, iangle, z₀ + 1, n, reversed)))
    else
        @inbounds S[i, iangle] = _pack(ntuple(k -> _flexible_value(sinogram, weights, limits, i, iangle, z₀ + k, n, reversed), Val(K)))
    end
end

@kernel function flexible_angles_kernel!(table, @Const(angles))
    i = @index(Global)
    @inbounds table[i] = _pack(_sincos_snapped(angles[i]))
end

# Length of the ray within the pixel (measured along u), and 1 / p and 1 / q.
# `e` is the offset of the ray to the pixel center in direction of v.
# In the coordinate system of the image the direction of the ray is (p, q)
@inline function _flexible_length(e::T, p::T, q::T, tol::T) where T
    # rays exactly on a grid line belong to the pixel with the higher index
    e += ifelse(iszero(q), p * tol, ifelse(iszero(p), -q * tol, zero(T)))
    ap, aq = max(abs(p), tol / 2), max(abs(q), tol / 2)
    # only one division for everything
    inv_pq = inv(ap * aq)
    w = clamp((abs(p) + abs(q)) / 2 - abs(e), zero(T), min(ap, aq)) * inv_pq
    return w, copysign(aq * inv_pq, p), copysign(ap * inv_pq, q)
end

# where the ray leaves and enters the pixel, relative to the pixel center
@inline function _flexible_exit_entrance(e::T, p⁻¹::T, q⁻¹::T, s::T, c::T, tol::T) where T
    wp, wq = e * s * p⁻¹, -e * c * q⁻¹
    hp, hq = abs(p⁻¹) / 2, abs(q⁻¹) / 2
    # no limit by the edges which are parallel to the ray, see `_flexible_length`
    limit = inv(tol)
    wp, hp = ifelse(hp ≥ limit, zero(T), wp), ifelse(hp ≥ limit, T(Inf), hp)
    wq, hq = ifelse(hq ≥ limit, zero(T), wq), ifelse(hq ≥ limit, T(Inf), hq)
    return max(wp - hp, wq - hq), min(wp + hp, wq + hq)
end

@inline function _flexible_weight(par, limits, i, A::T, B::T, s, c, u, v) where T
    e = muladd(B, u, A) - v
    p, q = muladd(-s, B, c), muladd(c, B, s)
    w, p⁻¹, q⁻¹ = _flexible_length(e, p, q, par.tol)
    if !isnothing(par.μ) && w > 0
        @inbounds ustart, _, ℓ, _ = _unpack(limits[i])
        wexit, _ = _flexible_exit_entrance(e, p⁻¹, q⁻¹, s, c, par.tol)
        w *= exp(-par.μ * ℓ * (ustart - u - wexit))
    end
    return w
end

@inline function _flexible_step(acc::NTuple{K, T}, S, lookup, lines, limits, par, row, s::T, c::T, u::T, v::T) where {K, T}
    i, pairs = _lookup_rays(lookup, par.m, u, v)
    while pairs > 0
        @inbounds A₁, B₁, A₂, B₂ = _unpack(lines[i])
        w₁ = _flexible_weight(par, limits, i, A₁, B₁, s, c, u, v)
        w₂ = _flexible_weight(par, limits, i + Int32(1), A₂, B₂, s, c, u, v)
        if K == 1
            if w₁ + w₂ > 0
                a, b = _load_two(S, row, i, Val(K))
                acc = _add_two(acc, w₁, a, w₂, b)
            end
        else
            if w₁ > 0
                acc = _add_one(acc, w₁, _load_first(S, row + i, Val(K)))
            end
            if w₂ > 0
                acc = _add_one(acc, w₂, _load_first(S, row + i + Int32(1), Val(K)))
            end
        end
        i += Int32(2)
        pairs -= Int32(1)
    end
    return acc
end

@inline function _flexible_block_step(acc::NTuple{KY}, S, lookup, lines, limits, par, row, s, c, x::T, y::T) where {KY, T}
    return @inline ntuple(Val(KY)) do k
        @inline
        yk = y + T(k - 1)
        u = muladd(c, x, s * yk)
        v = muladd(-s, x, c * yk)
        @inbounds _flexible_step(acc[k], S, lookup, lines, limits, par, row, s, c, u, v)
    end
end

@kernel function flexible_pixel_kernel!(img::AbstractArray{T}, @Const(S), @Const(table), @Const(lookup), @Const(lines), 
                                        @Const(limits), par, angle₀::Int32, angle₁::Int32, z₀, 
                                        ::Val{K}, ::Val{KY}) where {T, K, KY}
    ix, iy = @index(Global, NTuple)
    x = T(ix) - par.center[1]
    y = T((iy - 1) * KY + 1) - par.center[2]

    acc = ntuple(_ -> _zeros(Val(K), T), Val(KY))
    # the center of the image is at y = 0
    y_closest = clamp(zero(T), y, y + T(KY - 1))
    if _is_inner_pixel(x, y_closest, par.radius)
        stride = size(S, 1) % Int32
        row = (angle₀ - Int32(1)) * stride
        for iangle in angle₀:angle₁
            @inbounds s, c = _unpack(table[iangle])
            acc = _flexible_block_step(acc, S, lookup, lines, limits, par, row, s, c, x, y)
            row += stride
        end
    end

    Base.Cartesian.@nexprs 4 ky -> begin
        j_ky = (iy - 1) * KY + ky
        if ky ≤ KY && j_ky ≤ size(img, 2)
            inner_ky = _is_inner_pixel(x, y + T(ky - 1), par.radius)
            Base.Cartesian.@nexprs 16 k -> begin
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

# weight for a pixel where rays can start or end
@inline function _flexible_border_weight(par, lines, limits, i, s::T, c::T, x, y, u, v) where T
    @inbounds A, B, _, _ = _unpack(lines[i])
    @inbounds ustart, ugoal, ℓ, _ = _unpack(limits[i])
    e = muladd(B, u, A) - v
    p, q = muladd(-s, B, c), muladd(c, B, s)
    w, p⁻¹, q⁻¹ = _flexible_length(e, p, q, par.tol)
    wexit, wentrance = _flexible_exit_entrance(e, p⁻¹, q⁻¹, s, c, par.tol)
    # The point where the ray leaves the pixel has to be within the circle. One coordinate is exactly on the grid
    xexit, yexit = muladd(wexit, p, -e * s), muladd(wexit, q, e * c)
    xface, yface = -copysign(T(0.5), p), -copysign(T(0.5), q)
    on_xface = iszero(q) || (!iszero(p) && abs(xexit - xface) ≤ abs(yexit - yface))
    xexit, yexit = x + ifelse(on_xface, xface, xexit), y + ifelse(on_xface, yexit, yface)
    inside = xexit^2 + yexit^2 ≤ (par.radius + T(0.5))^2
    valid = w > 0 && inside && u + wentrance > ugoal && u + wexit < ustart
    w = ifelse(u + wentrance > ustart, ustart - u - wexit, w)
    E = isnothing(par.μ) ? one(T) : exp(-par.μ * ℓ * (ustart - u - wexit))
    return ifelse(valid, w * E, zero(T))
end

@kernel function flexible_border_kernel!(img::AbstractArray{T}, @Const(S), @Const(pixels), @Const(table), @Const(lookup), @Const(lines), 
                                         @Const(limits), par, n_angles::Int32, z₀, ::Val{K}) where {T, K}
    @inbounds ix, iy = pixels[@index(Global)]
    x = T(ix) - par.center[1]
    y = T(iy) - par.center[2]
    acc = _zeros(Val(K), T)
    stride = size(S, 1) % Int32
    row = Int32(0)
    for iangle in Int32(1):n_angles
        @inbounds s, c = _unpack(table[iangle])
        u = muladd(c, x, s * y)
        v = muladd(-s, x, c * y)
        first_ray, pairs = _lookup_rays(lookup, par.m, u, v)
        for i in first_ray:min(first_ray + Int32(2) * pairs - Int32(1), par.n)
            w = _flexible_border_weight(par, lines, limits, i, s, c, x, y, u, v)
            if w > 0
                acc = _add_one(acc, w, _load_first(S, row + i, Val(K)))
            end
        end
        row += stride
    end
    Base.Cartesian.@nexprs 16 k -> begin
        if k ≤ K && z₀ + k ≤ size(img, 3)
            @inbounds img[ix, iy, z₀ + k] = acc[min(k, K)]
        end
    end
end

# Whether the rays do not cross each other within the considered region. 
# Returns `nothing` or whether the order of the rays needs to be reversed.
function _ray_order(geometry)
    hin, hout = Array.(_sorted_heights(geometry))
    length(hin) ≤ FLEXIBLE_MAX_RAYS || return nothing
    issorted(hin) && issorted(hout) && return false
    issorted(hin, rev=true) && issorted(hout, rev=true) && return true
    return nothing
end

function _backproject_pixels_flexible(sinogram::AbstractArray{T, 3}, angles, weights, geometry, μ, 
                                      reversed=_ray_order(geometry)) where T
    (N₁, N₂), Nz = _image_size(geometry), size(sinogram, 3)
    n, n_angles = size(sinogram, 1), size(sinogram, 2)
    backend = KernelAbstractions.get_backend(sinogram)
    img = similar(sinogram, (N₁, N₂, Nz))

    region = _region(geometry, T)
    radius, distance = region isa CircleRegion ? (region.radius, region.radius) : (nothing, region.distance)
    # pixels of a block can be up to 3 pixels outside of the circle, see `flexible_lookup_kernel!`
    m = 2 * FLEXIBLE_CELLS * (ceil(Int, distance) + 5) + 1
    par = FlexibleParameters(_center(geometry, T), radius, distance, _tie_tolerance(geometry, T), Int32(n), Int32(m), 
                             isnothing(μ) ? nothing : T(μ))

    in_height, out_height = _ray_heights(sinogram, geometry)
    # one more to be able to always process two rays
    lines = similar(sinogram, Packed{4, T}, (n + 1,))
    limits = similar(lines)
    flexible_rays_kernel!(backend)(lines, limits, in_height, out_height, region, n, reversed, ndrange=n + 1)
    lookup = similar(sinogram, UInt32, (m, m))
    flexible_lookup_kernel!(backend)(lookup, lines, par, ndrange=(m, m))
    table = similar(sinogram, Packed{2, T}, (n_angles,))
    flexible_angles_kernel!(backend)(table, angles, ndrange=n_angles)
    pixels = _border_pixels(sinogram, par, geometry)

    K = _batch_slices(Nz)
    KY = Nz == 1 ? Val(4) : Val(1)
    S = similar(sinogram, _packed_type(K, T), (n + 1, n_angles))

    pack! = flexible_pack_sinogram!(backend)
    kernel! = flexible_pixel_kernel!(backend, _workgroupsize(backend))
    border_kernel! = flexible_border_kernel!(backend, 64)
    for z₀ in 0:_value(K):Nz-1
        pack!(S, sinogram, weights, limits, z₀, n, reversed, K, ndrange=size(S))
        for angle₀ in 1:ANGLES_PIXELS:n_angles
            angle₁ = min(n_angles, angle₀ + ANGLES_PIXELS - 1)
            kernel!(img, S, table, lookup, lines, limits, par, Int32(angle₀), Int32(angle₁), z₀, K, KY,
                    ndrange=(N₁, cld(N₂, _value(KY))))
        end
        isnothing(pixels) || border_kernel!(img, S, pixels, table, lookup, lines, limits, par, Int32(n_angles), z₀, K, 
                                            ndrange=length(pixels))
    end
    KernelAbstractions.synchronize(backend)
    return img
end
