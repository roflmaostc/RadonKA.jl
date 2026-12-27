# Pixel driven backprojection for rays which are not parallel or not equally spaced.
#
# Seen from the detector, the rays are the same for all angles. In this rotated coordinate system
# a ray is the line `v(u) = A + B * u` and it is marching in the direction of `-u`.
# A lookup table in the rotated coordinate system stores which rays are close to each position.
#
# If the rays do not cross each other, the rays which are close to a pixel are contiguous. Otherwise, there can be several 
# groups of contiguous rays, for example in the caustic of a cylindrical vial. Each group is stored in another layer of the table.

# cells of the lookup table per pixel
const FLEXIBLE_CELLS = 1
# If more rays cross each other, the rays are followed instead
const FLEXIBLE_MAX_LAYERS = 8
# limited by the encoding of the lookup table
const FLEXIBLE_MAX_RAYS = 8000
# number of rays which can be skipped at once during the creation of the lookup table
const FLEXIBLE_MAX_SKIP = 64

# pixel center to the corner
_half_diagonal(::Type{T}) where T = T(0.7072)

struct FlexibleParameters{T, R, E, M}
    center::NTuple{2, T}
    # radius of the circle, `nothing` if the full image is considered
    radius::R
    # edges of the image, see `_image_edges`
    edges::E
    # All pixels are closer to the center
    distance::T
    tol::T
    # number of rays
    n::Int32
    # size of a layer of the lookup table is (m, m)
    m::Int32
    # constant absorption or nothing
    μ::M
end

@inline _ray_limits(region::CircleRegion{T}, hin, hout) where T =
    sqrt(max(zero(T), region.radius^2 - hin^2)) + T(0.5), -sqrt(max(zero(T), region.radius^2 - hout^2))
@inline _ray_limits(region::RectangleRegion, hin, hout) = region.distance, -region.distance

# Returns A, B, and the positions `u` of the entrance and the goal
@inline function _flexible_ray(in_height::AbstractArray{T}, out_height, i, region, n) where T
    # padding, this ray never hits a pixel
    i > n && return T(Inf), zero(T), zero(T), zero(T)
    @inbounds hin, hout = in_height[i], out_height[i]
    ustart, ugoal = _ray_limits(region, hin, hout)
    B = (hin - hout) / (ustart - ugoal)
    return hin - B * ustart, B, ustart, ugoal
end

# `lines` stores A and B of the ray and of the next one, `limits` the entrance, goal and length per u
@kernel function flexible_rays_kernel!(lines, limits, @Const(in_height::AbstractArray{T}), @Const(out_height), 
                                       region, n) where T
    i = @index(Global)
    A, B, ustart, ugoal = _flexible_ray(in_height, out_height, i, region, n)
    A₂, B₂, _, _ = _flexible_ray(in_height, out_height, i + 1, region, n)
    @inbounds lines[i] = _pack((A, B, A₂, B₂))
    @inbounds limits[i] = _pack((ustart, ugoal, sqrt(one(T) + B^2), zero(T)))
end

# The candidates are processed in pairs. Store the first ray, whether there is another group in the next layer, and the number of pairs
@inline function _encode_rays(first_ray, last_ray, more)
    pairs = (last_ray - first_ray + Int32(2)) ÷ Int32(2)
    return ((first_ray % UInt32) << 14) | (UInt32(more) << 13) | (pairs % UInt32)
end
@inline _decode_rays(entry::UInt32) = 
    (entry >> 14) % Int32, (entry & 0x00001fff) % Int32, !iszero(entry & 0x00002000)

# The cells of a block of 8 x 4 are stored next to each other, therefore neighbouring pixels access the same cache lines for each angle.
@inline function _cell_index(iu::Int32, iv::Int32, m::Int32)
    block = (iu >> 3) + (iv >> 2) * (m >> 3)
    return (block << 5) + ((iv & Int32(3)) << 3) + (iu & Int32(7)) + Int32(1)
end
@inline function _lookup_cell(m::Int32, u, v)
    iu, _ = _nearest(u * FLEXIBLE_CELLS)
    iv, _ = _nearest(v * FLEXIBLE_CELLS)
    return _cell_index(iu + m ÷ Int32(2), iv + m ÷ Int32(2), m)
end

# Stores the groups of contiguous rays which are close to a cell, or only counts them if `count_only`.
# At the same `u` and within the considered region, `v` of the next `FLEXIBLE_MAX_SKIP` rays differs at most by `steps[i]` 
# from one ray to the next one. So if a ray is far away, the next ones can be skipped. 
# `max_length` is the maximum length of a ray per u.
@kernel function flexible_lookup_kernel!(lookup, @Const(lines), @Const(steps), par::FlexibleParameters{T}, max_length::T, 
                                         ::Val{count_only}) where {T, count_only}
    iu, iv = @index(Global, NTuple)
    u, v = T(iu - 1 - par.m ÷ 2) / FLEXIBLE_CELLS, T(iv - 1 - par.m ÷ 2) / FLEXIBLE_CELLS
    # the pixel center is somewhere in this cell, and the ray hits the pixel somewhere
    margin = _half_diagonal(T) + _half_diagonal(T) / FLEXIBLE_CELLS + T(0.01)
    cell = _cell_index((iu - 1) % Int32, (iv - 1) % Int32, par.m)
    n_cells = par.m * par.m

    first_ray, last_ray, groups = Int32(0), Int32(0), Int32(0)
    # everything else does not touch the circle
    i = u^2 + v^2 ≤ (par.distance + 3)^2 ? Int32(1) : par.n + Int32(1)
    while i ≤ par.n
        @inbounds A, B, _, _ = _unpack(lines[i])
        e = abs(muladd(B, u, A) - v)
        if e ≤ margin * sqrt(one(T) + B^2)
            # the rays are processed in pairs, so a single one in between does not matter
            if groups > 0 && i ≤ last_ray + Int32(2)
                last_ray = i
            else
                if groups > 0 && !count_only
                    @inbounds lookup[cell + (groups - Int32(1)) * n_cells] = _encode_rays(first_ray, last_ray, true)
                end
                groups += Int32(1)
                first_ray, last_ray = i, i
            end
            i += Int32(1)
        else
            @inbounds skip = min((e - margin * max_length) / steps[i], T(FLEXIBLE_MAX_SKIP))
            i += max(Int32(1), unsafe_trunc(Int32, skip))
        end
    end
    if count_only
        @inbounds lookup[cell] = groups % UInt32
    else
        entry = groups > 0 ? _encode_rays(first_ray, last_ray, false) : zero(UInt32)
        @inbounds lookup[cell + max(groups - Int32(1), Int32(0)) * n_cells] = entry
    end
end

@inline function _flexible_value(sinogram::AbstractArray{T}, weights, limits, i, iangle, iz, n) where T
    i > n && return zero(T)
    return @inbounds weights[i] * _unpack(limits[i])[3] * _get_or_zero(sinogram, i, iangle, iz)
end

@kernel function flexible_pack_sinogram!(S, @Const(sinogram::AbstractArray{T}), @Const(weights), @Const(limits), 
                                         z₀, n, ::Val{K}) where {T, K}
    i, iangle = @index(Global, NTuple)
    if K == 1
        @inbounds S[i, iangle] = _pack((_flexible_value(sinogram, weights, limits, i, iangle, z₀ + 1, n), 
                                        _flexible_value(sinogram, weights, limits, i + 1, iangle, z₀ + 1, n)))
    else
        @inbounds S[i, iangle] = _pack(ntuple(k -> _flexible_value(sinogram, weights, limits, i, iangle, z₀ + k, n), Val(K)))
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
    inv_pq = @fastmath inv(ap * aq)
    w = @fastmath min(max((abs(p) + abs(q)) / 2 - abs(e), zero(T)), min(ap, aq)) * inv_pq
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

# where the ray enters the image, see `_image_entrance`
@inline function _flexible_entrance((lo, hi), A, p, q, p⁻¹, q⁻¹, s, c)
    up = (ifelse(p ≥ 0, hi[1], lo[1]) + s * A) * p⁻¹
    uq = (ifelse(q ≥ 0, hi[2], lo[2]) - c * A) * q⁻¹
    return min(up, uq)
end

@inline function _flexible_weight(par, limits, i, A::T, B::T, s, c, u, v) where T
    e = muladd(B, u, A) - v
    p, q = muladd(-s, B, c), muladd(c, B, s)
    w, p⁻¹, q⁻¹ = _flexible_length(e, p, q, par.tol)
    if !isnothing(par.μ) && w > 0
        @inbounds ustart, _, ℓ, _ = _unpack(limits[i])
        isnothing(par.edges) || (ustart = _flexible_entrance(par.edges, A, p, q, p⁻¹, q⁻¹, s, c))
        wexit, _ = _flexible_exit_entrance(e, p⁻¹, q⁻¹, s, c, par.tol)
        w *= exp(-par.μ * ℓ * (ustart - u - wexit))
    end
    return w
end

@inline function _flexible_step(acc::NTuple{K, T}, S, lookup, lines, limits, par, row, s::T, c::T, u::T, v::T) where {K, T}
    cell = _lookup_cell(par.m, u, v)
    more = true
    while more
        @inbounds i, pairs, more = _decode_rays(lookup[cell])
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
        cell += par.m * par.m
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
                                        ::Val{K}, ::Val{KY}, tiled) where {T, K, KY}
    I = @index(Global, NTuple)
    ix, iy = _tiled_index(I, tiled)
    x = T(ix) - par.center[1]
    y = T((iy - 1) * KY + 1) - par.center[2]

    acc = ntuple(_ -> _zeros(Val(K), T), Val(KY))
    # the center of the image is at y = 0
    y_closest = clamp(zero(T), y, y + T(KY - 1))
    # the ndrange can be larger than the image, see `_pixel_groups`
    if ix ≤ size(img, 1) && (iy - 1) * KY < size(img, 2) && _is_inner_pixel(x, y_closest, par.radius)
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
        if ky ≤ KY && j_ky ≤ size(img, 2) && ix ≤ size(img, 1)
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

# all slices are processed by one kernel, see `pixels_border_kernel!`
@kernel function flexible_border_kernel!(img::AbstractArray{T}, @Const(sinogram), @Const(weights), @Const(pixels), @Const(table), 
                                         @Const(lookup), @Const(lines), @Const(limits), par, ::Val{K}) where {T, K}
    ipixel, iz = @index(Global, NTuple)
    @inbounds ix, iy = pixels[ipixel]
    z₀ = (iz - 1) * K
    x = T(ix) - par.center[1]
    y = T(iy) - par.center[2]
    acc = _zeros(Val(K), T)
    for iangle in Int32(1):(size(sinogram, 2) % Int32)
        @inbounds s, c = _unpack(table[iangle])
        u = muladd(c, x, s * y)
        v = muladd(-s, x, c * y)
        cell = _lookup_cell(par.m, u, v)
        more = true
        while more
            @inbounds first_ray, pairs, more = _decode_rays(lookup[cell])
            for i in first_ray:min(first_ray + Int32(2) * pairs - Int32(1), par.n)
                w = _flexible_border_weight(par, lines, limits, i, s, c, x, y, u, v)
                if w > 0
                    @inbounds w *= weights[i] * _unpack(limits[i])[3]
                    acc = _add_one(acc, w, ntuple(k -> _get_or_zero(sinogram, i, iangle, z₀ + k), Val(K)))
                end
            end
            cell += par.m * par.m
        end
    end
    Base.Cartesian.@nexprs 16 k -> begin
        if k ≤ K && z₀ + k ≤ size(img, 3)
            @inbounds img[ix, iy, z₀ + k] = acc[min(k, K)]
        end
    end
end

# Returns `nothing` if too many rays cross each other
function _flexible_lookup(lines, par::FlexibleParameters{T}) where T
    backend, m = KernelAbstractions.get_backend(lines), Int(par.m)
    lines_cpu = map(_unpack, Array(lines)[1:par.n])
    max_length = maximum(((_, B, _, _),) -> sqrt(one(T) + B^2), lines_cpu)
    # The last ray has no successor. `par.distance + 3` is the maximum of `u`
    step = [abs(A₂ - A) + abs(B₂ - B) * (par.distance + 3) for (A, B, A₂, B₂) in lines_cpu[1:end-1]]
    steps = [maximum(view(step, i:min(i + FLEXIBLE_MAX_SKIP - 1, par.n - 1)), init=T(1e-3)) for i in 1:par.n]
    steps = copyto!(similar(lines, T, (par.n,)), steps)

    kernel! = flexible_lookup_kernel!(backend)
    lookup = similar(lines, UInt32, (m * m,))
    kernel!(lookup, lines, steps, par, max_length, Val(true), ndrange=(m, m))
    n_layers = max(1, Int(maximum(lookup)))
    n_layers > FLEXIBLE_MAX_LAYERS && return nothing
    n_layers == 1 || (lookup = similar(lookup, (m * m * n_layers,)))
    kernel!(lookup, lines, steps, par, max_length, Val(false), ndrange=(m, m))
    return lookup
end

function _backproject_pixels_flexible!(img, sinogram::AbstractArray{T, 3}, angles, weights, geometry, μ) where T
    (N₁, N₂), Nz = _image_size(geometry), size(sinogram, 3)
    n, n_angles = size(sinogram, 1), size(sinogram, 2)
    backend = KernelAbstractions.get_backend(sinogram)

    region = _region(geometry, T)
    radius, distance = region isa CircleRegion ? (region.radius, region.radius) : (nothing, region.distance)
    # Pixels of a block can be up to 3 pixels outside of the circle. Multiple of 8, see `_cell_index`
    m = 16 * cld(FLEXIBLE_CELLS * (ceil(Int, distance) + 5) + 1, 8)
    par = FlexibleParameters(_center(geometry, T), radius, _image_edges(geometry, μ, T), distance, _tie_tolerance(geometry, T), Int32(n), Int32(m), 
                             isnothing(μ) ? nothing : T(μ))

    in_height, out_height = _ray_heights(sinogram, geometry)
    # one more to be able to always process two rays
    lines = _similar_packed(sinogram, Packed{4, T}, (n + 1,))
    limits = _similar_packed(sinogram, Packed{4, T}, (n + 1,))
    flexible_rays_kernel!(backend)(lines, limits, in_height, out_height, region, n, ndrange=n + 1)
    lookup = _flexible_lookup(lines, par)
    # too many rays cross each other
    isnothing(lookup) && return _backproject_lockstep!(img, sinogram, angles, weights, geometry, μ)
    table = _similar_packed(sinogram, Packed{2, T}, (n_angles,))
    flexible_angles_kernel!(backend)(table, angles, ndrange=n_angles)
    pixels = _border_pixels(sinogram, par, geometry)

    args = (table, lookup, lines, limits, par)
    if Nz == 1
        _flexible_slices!(img, sinogram, weights, 0, Val(1), Val(4), args)
    else
        # The geometry is expensive, therefore share it with as many slices as possible
        for z₀ in 0:16:Nz-1
            K = Nz - z₀ > 8 ? Val(16) : Nz - z₀ > 4 ? Val(8) : Val(4)
            _flexible_slices!(img, sinogram, weights, z₀, K, Val(1), args)
        end
    end
    if !isnothing(pixels)
        K = _batch_slices(Nz)
        flexible_border_kernel!(backend, 64)(img, sinogram, weights, pixels, args..., K, ndrange=(length(pixels), cld(Nz, _value(K))))
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

# K slices starting after z₀
function _flexible_slices!(img, sinogram::AbstractArray{T}, weights, z₀, K, KY, (table, lookup, lines, limits, par)) where T
    backend = KernelAbstractions.get_backend(sinogram)
    n, n_angles = size(sinogram, 1), size(sinogram, 2)
    S = _similar_packed(sinogram, _packed_type(K, T), (n + 1, n_angles))
    flexible_pack_sinogram!(backend)(S, sinogram, weights, limits, z₀, n, K, ndrange=size(S))
    groupsize, tiled, ndrange = _pixel_groups(backend, size(img, 1), cld(size(img, 2), _value(KY)))
    kernel! = flexible_pixel_kernel!(backend, groupsize)
    for angle₀ in 1:ANGLES_PIXELS:n_angles
        angle₁ = min(n_angles, angle₀ + ANGLES_PIXELS - 1)
        kernel!(img, S, table, lookup, lines, limits, par, Int32(angle₀), Int32(angle₁), z₀, K, KY, tiled; ndrange)
    end
    return nothing
end
