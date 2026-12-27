# Pixel driven backprojection for equally spaced, parallel rays
#
# For parallel rays, the intersection length of a ray with a pixel is a trapezoidal function of their distance.
# Hence, the backprojection can be evaluated for each pixel and does not need atomic operations.

# number of angles which are processed at once.
# The corresponding part of the sinogram should fit into the cache.
const ANGLES_PIXELS = 256

# constants for each angle. `v = -s * x + c * y` is the detector coordinate of a pixel
struct AngleConstants{T}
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
    return AngleConstants(dx, dy, d₀, a, b, s, c, Lmax, s⁻¹, c⁻¹, hs, hc)
end

function _allocate_angles(prototype::AbstractArray{T}, n) where T
    packed() = _similar_packed(prototype, Packed{4, T}, (n,))
    return packed(), similar(prototype, T, (n,)), packed(), packed()
end

@kernel function pixels_angles_kernel!(table, @Const(angles::AbstractArray{T}), h₀, Δ, tol) where T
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
const DETECTOR_PADDING = 2

@kernel function pixels_pack_kernel!(S, @Const(sinogram::AbstractArray{T}), @Const(weights), @Const(table), 
                                     z₀, ::Val{K}) where {T, K}
    i, iangle = @index(Global, NTuple)
    j = i - DETECTOR_PADDING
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

struct PixelParameters{T, R, E, M}
    center::NTuple{2, T}
    # `nothing` if the full image is considered
    radius::R
    # lower and upper edges of the image relative to the center, see `_image_edges`
    edges::E
    h₀::T
    Δ::T
    n::Int32
    # constant absorption or nothing
    μ::M
end

# `x` is never NaN. Without the checks for NaN this is a single instruction on a GPU
@inline _clamp01(x::T) where T = @fastmath min(one(T), max(zero(T), x))

# Position along the ray (relative to the pixel center) where the ray leaves the pixel, and where it enters.
# `d` is the distance of the ray to the center. The ray is marching in the direction of -(c, s)
@inline function _pixel_exit_entrance(d, ang)
    ux = d * ang.s * ang.c⁻¹
    uy = -d * ang.c * ang.s⁻¹
    return max(ux - ang.hc, uy - ang.hs), min(ux + ang.hc, uy + ang.hs)
end

# Weights are relative to `Lmax`. `δ` is the signed distance (in index units) of the ray to the pixel center 
@inline _pixel_weight(ang, δ) = _clamp01(muladd(-ang.b, abs(δ), ang.a))

# Position along the ray where it enters the image. `d` is the distance of the ray to the center of rotation
@inline function _image_entrance((lo, hi), d::T, ang) where T
    ux = (ifelse(ang.c > 0, hi[1], lo[1]) + d * ang.s) * ang.c⁻¹
    uy = (ifelse(ang.s > 0, hi[2], lo[2]) - d * ang.c) * ang.s⁻¹
    return min(ifelse(iszero(ang.c), T(Inf), ux), ifelse(iszero(ang.s), T(Inf), uy))
end

# Weight for a pixel completely within the circle, or for all pixels if there is no circle. `t` is the position of the pixel
@inline _pixel_weight(::Nothing, par, ang, δ, t, uc, xstart) = _pixel_weight(ang, δ)
@inline function _pixel_weight(μ::Number, par, ang, δ, t, uc, xstart)
    ulo, _ = _pixel_exit_entrance(δ * par.Δ, ang)
    ustart = isnothing(par.edges) ? xstart : _image_entrance(par.edges, muladd(t + δ, par.Δ, par.h₀), ang)
    return _pixel_weight(ang, δ) * exp(-μ * (ustart - uc - ulo))
end

@inline _load_xstart(::Nothing, i) = nothing, nothing
@inline _load_xstart(xstart, i) = @inbounds _unpack(xstart[i])

# `t` is the detector position of the pixel in index units, `uc` the position along the ray.
# At most two rays intersect the pixel
@inline function _pixel_step(acc::NTuple{K, T}, S, xstart, par, ang, row, t, uc, ::Val{2}) where {K, T}
    # outside of the detector only the padded zeros are accessed
    i, f = _nearest(min(max(t - T(0.5), T(-1.5)), T(par.n) - T(0.5)))
    xa, xb = _load_xstart(xstart, i + Int32(1 + DETECTOR_PADDING))
    wa = _pixel_weight(par.μ, par, ang, -(f + T(0.5)), t, uc, xa)
    wb = _pixel_weight(par.μ, par, ang, T(0.5) - f, t, uc, xb)
    a, b = _load_two(S, row, i, Val(K))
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
            xa, _ = _load_xstart(xstart, i + Int32(1 + DETECTOR_PADDING))
            w = _pixel_weight(par.μ, par, ang, j - t, t, uc, xa)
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
@inline _is_inner_pixel(x, y, ::Nothing) = true
@inline _is_inner_pixel(x::T, y::T, radius::T) where T = x^2 + y^2 < max(zero(T), radius - T(0.7072))^2
# no ray reaches the pixel
@inline _is_outer_pixel(x::T, y::T, radius::T) where T = x^2 + y^2 > (radius + T(0.5) + T(0.7072))^2

# On a GPU, 32 consecutive work items execute the same instruction at the same time. If they handle a compact block of
# 8 x 4 pixels instead of a line of 32 pixels, they access fewer cache lines of the sinogram.
# This reorders the pixels within a workgroup of the size `TILED_GROUP`.
const TILED_GROUP = (32, 8)
@inline _tiled_index(I, ::Val{false}) = I
@inline function _tiled_index((ix, iy), ::Val{true})
    x, y = (ix - 1) % Int32, (iy - 1) % Int32
    lane, warp = x & Int32(31), y & Int32(7)
    tx = (x - lane) + ((warp & Int32(3)) << 3) + (lane & Int32(7))
    ty = (y - warp) + (warp & Int32(4)) + (lane >> 3)
    return tx + Int32(1), ty + Int32(1)
end

# workgroup size, whether the pixels are reordered, and the ndrange, which has to be a multiple of the size of the group
_pixel_groups(backend, N₁, N₂) = TILED_GROUP, Val(true), TILED_GROUP .* cld.((N₁, N₂), TILED_GROUP)
_pixel_groups(backend::KernelAbstractions.CPU, N₁, N₂) = _workgroupsize(backend), Val(false), (N₁, N₂)

# KY pixels are handled by one work item to share the constants of the angles 
@kernel function pixels_kernel!(img::AbstractArray{T}, @Const(S), table, xstart, par, angle₀::Int32, 
                                    angle₁::Int32, z₀, ::Val{K}, ::Val{KY}, ::Val{R}, tiled) where {T, K, KY, R}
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
        row = (angle₀ - Int32(1)) * stride + Int32(1 + DETECTOR_PADDING)
        for iangle in angle₀:angle₁
            ang = _load_angle(table, iangle)
            acc = _pixel_block_step(acc, S, xstart, par, ang, row, x, y, Val(R))
            row += stride
        end
    end

    Base.Cartesian.@nexprs 4 ky -> begin
        j_ky = (iy - 1) * KY + ky
        if ky ≤ KY && j_ky ≤ size(img, 2) && ix ≤ size(img, 1)
            inner_ky = _is_inner_pixel(x, y + T(ky - 1), par.radius)
            Base.Cartesian.@nexprs 8 k -> begin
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

# There are only a few pixels at the border but they are more expensive. A separate kernel avoids divergence.
# All slices are processed by one kernel, otherwise there is not enough work for a GPU. It reads the sinogram directly.
@kernel function pixels_border_kernel!(img::AbstractArray{T}, @Const(sinogram), @Const(weights), @Const(pixels), table, par, 
                                       ::Val{K}, ::Val{R}) where {T, K, R}
    ipixel, iz = @index(Global, NTuple)
    @inbounds ix, iy = pixels[ipixel]
    z₀ = (iz - 1) * K
    x = T(ix) - par.center[1]
    y = T(iy) - par.center[2]
    acc = _zeros(Val(K), T)
    for iangle in Int32(1):(size(sinogram, 2) % Int32)
        ang = _load_angle(table, iangle)
        t = muladd(x, ang.dx, muladd(y, ang.dy, ang.d₀))
        uc = muladd(ang.c, x, ang.s * y)
        j₀ = R == 2 ? floor(t) : ceil(t - ang.a / ang.b)
        for r in 0:R-1
            j = j₀ + T(r)
            if zero(T) ≤ j < T(par.n)
                w = _border_pixel_weight(par, ang, j - t, muladd(j, par.Δ, par.h₀), x, y, uc)
                if w > 0
                    i = unsafe_trunc(Int32, j) + Int32(1)
                    @inbounds w *= ang.Lmax * weights[i]
                    acc = _add_one(acc, w, ntuple(k -> _get_or_zero(sinogram, i, iangle, z₀ + k), Val(K)))
                end
            end
        end
    end
    Base.Cartesian.@nexprs 4 k -> begin
        if k ≤ K && z₀ + k ≤ size(img, 3)
            @inbounds img[ix, iy, z₀ + k] = acc[min(k, K)]
        end
    end
end


# ---------------------------------------------------------------------------------------------
# host functions

# Returns first height and the spacing of parallel, equidistant rays. Otherwise nothing.
_equal_spacing(geometry, ::Type{T}) where T = nothing
function _equal_spacing(geometry::RadonParallel, ::Type{T}) where T
    h = geometry.in_height isa AbstractRange ? geometry.in_height : Array(geometry.in_height)
    length(h) == 1 && return T(only(h)), one(T)
    h₀, Δ = first(h), (last(h) - first(h)) / (length(h) - 1)
    # with a very high sampling, the ray driven method is more suitable
    abs(Δ) < 1 // 64 && return nothing
    tol = _tie_tolerance(geometry, T)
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
            y = T(iy) - par.center[2]
            # skip most of the outer pixels
            half_width = ceil(Int, sqrt(max(zero(T), (par.radius + 2)^2 - y^2)))
            start = step == 1 ? max(first_ix, N ÷ 2 + 1 - half_width) : min(first_ix, N ÷ 2 + 1 + half_width)
            for ix in start:step:last_ix
                x = T(ix) - par.center[1]
                _is_inner_pixel(x, y, par.radius) && break
                _is_outer_pixel(x, y, par.radius) || push!(pixels, (ix, iy))
            end
        end
    end
    return pixels
end

_center(geometry, ::Type{T}) where T = T.(_center_pixel(geometry))
_center(geometry::RadonRectangle, ::Type{T}) where T = T.(geometry.center)

# The absorption starts where the ray enters the image. For circles, the position does not depend on the angle, so this is not required.
_image_edges(geometry, μ, ::Type{T}) where T = nothing
_image_edges(geometry::RadonRectangle, μ::Number, ::Type{T}) where T =
    T.(0.5 .- geometry.center), T.(geometry.size .+ 0.5 .- geometry.center)

# The full image is considered, all pixels are the same
_border_pixels(prototype, par, geometry::RadonRectangle) = nothing
function _border_pixels(prototype, par, geometry::RadonCircle)
    pixels = _border_pixels(par, geometry.N)
    return copyto!(similar(prototype, eltype(pixels), size(pixels)), pixels)
end

function _backproject_pixels!(img, sinogram::AbstractArray{T, 3}, angles, weights, geometry, μ, h₀, Δ) where T
    (N₁, N₂), Nz = _image_size(geometry), size(sinogram, 3)
    n, n_angles = size(sinogram, 1), size(sinogram, 2)
    backend = KernelAbstractions.get_backend(sinogram)

    table = _allocate_angles(sinogram, n_angles)
    pixels_angles_kernel!(backend)(table, angles, h₀, Δ, _tie_tolerance(geometry, T), ndrange=n_angles)

    radius = geometry isa RadonCircle ? T((geometry.N - 1) ÷ 2) : nothing
    edges = _image_edges(geometry, μ, T)
    μ_T = isnothing(μ) ? nothing : T(μ)
    xstart = nothing
    if !isnothing(μ) && isnothing(edges)
        # start position of each ray and of the next one, padded in the same way as the sinogram
        position(i) = sqrt(max(zero(T), radius^2 - (h₀ + (i - 1) * Δ)^2)) + T(0.5)
        table_xstart = [_pack((position(i), position(i + 1))) for i in (1:n+2*DETECTOR_PADDING) .- DETECTOR_PADDING]
        xstart = copyto!(_similar_packed(sinogram, Packed{2, T}, size(table_xstart)), table_xstart)
    end
    par = PixelParameters(_center(geometry, T), radius, edges, h₀, Δ, Int32(n), μ_T)
    pixels = _border_pixels(sinogram, par, geometry)

    # The exponential function is expensive, therefore share it with more slices
    K = Nz == 1 ? Val(1) : isnothing(μ) || Nz ≤ 4 ? Val(4) : Val(8)
    KY = Nz == 1 ? Val(4) : Val(2)
    # number of rays which can intersect a pixel
    R = abs(Δ) ≥ 1 ? Val(2) : Val(floor(Int, sqrt(2) / abs(Δ)) + 2)
    S = _similar_packed(sinogram, _packed_type(K, T), (n + 2 * DETECTOR_PADDING, n_angles))

    pack! = pixels_pack_kernel!(backend)
    groupsize, tiled, ndrange = _pixel_groups(backend, N₁, cld(N₂, _value(KY)))
    kernel! = pixels_kernel!(backend, groupsize)
    for z₀ in 0:_value(K):Nz-1
        pack!(S, sinogram, weights, table, z₀, K, ndrange=size(S))
        for angle₀ in 1:ANGLES_PIXELS:n_angles
            angle₁ = min(n_angles, angle₀ + ANGLES_PIXELS - 1)
            kernel!(img, S, table, xstart, par, Int32(angle₀), Int32(angle₁), z₀, K, KY, R, tiled; ndrange)
        end
    end
    if !isnothing(pixels)
        K_border = Val(min(_value(K), 4))
        pixels_border_kernel!(backend, 64)(img, sinogram, weights, pixels, table, par, K_border, R, 
                                           ndrange=(length(pixels), cld(Nz, _value(K_border))))
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end
