# Pixel driven backprojection for equally spaced, parallel rays
#
# For parallel rays, the intersection length of a ray with a pixel is a trapezoidal function of their distance.
# Hence, the backprojection can be evaluated for each pixel and does not need atomic operations.

# number of slices which are processed at once
const SLICES_PIXELS = 4
# number of angles which are processed at once.
# The corresponding part of the sinogram should fit into the cache.
const ANGLES_PIXELS = 128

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
    packed() = similar(prototype, Packed{4, T}, (n,))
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

struct PixelParameters{T, R, M}
    center::NTuple{2, T}
    # `nothing` if the full image is considered
    radius::R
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
    xa, xb = _load_xstart(xstart, i + Int32(1 + DETECTOR_PADDING))
    wa = _pixel_weight(par.μ, par, ang, -(f + T(0.5)), uc, xa)
    wb = _pixel_weight(par.μ, par, ang, T(0.5) - f, uc, xb)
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
@inline _is_inner_pixel(x, y, ::Nothing) = true
@inline _is_inner_pixel(x::T, y::T, radius::T) where T = x^2 + y^2 < max(zero(T), radius - T(0.7072))^2
# no ray reaches the pixel
@inline _is_outer_pixel(x::T, y::T, radius::T) where T = x^2 + y^2 > (radius + T(0.5) + T(0.7072))^2

# KY pixels are handled by one work item to share the constants of the angles 
@kernel function pixels_kernel!(img::AbstractArray{T}, @Const(S), table, xstart, par, angle₀::Int32, 
                                    angle₁::Int32, z₀, ::Val{K}, ::Val{KY}, ::Val{R}) where {T, K, KY, R}
    ix, iy = @index(Global, NTuple)
    x = T(ix) - par.center[1]
    y = T((iy - 1) * KY + 1) - par.center[2]

    acc = ntuple(_ -> _zeros(Val(K), T), Val(KY))
    # the center of the image is at y = 0
    y_closest = clamp(zero(T), y, y + T(KY - 1))
    if _is_inner_pixel(x, y_closest, par.radius)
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
@kernel function pixels_border_kernel!(img::AbstractArray{T}, @Const(S), @Const(pixels), table, par, 
                                     n_angles::Int32, z₀, ::Val{K}, ::Val{R}) where {T, K, R}
    @inbounds ix, iy = pixels[@index(Global)]
    x = T(ix) - par.center[1]
    y = T(iy) - par.center[2]
    acc = _zeros(Val(K), T)
    stride = size(S, 1) % Int32
    row = Int32(1 + DETECTOR_PADDING)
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

# The full image is considered, all pixels are the same
_border_pixels(prototype, par, geometry::RadonRectangle) = nothing
function _border_pixels(prototype, par, geometry::RadonCircle)
    pixels = _border_pixels(par, geometry.N)
    return copyto!(similar(prototype, eltype(pixels), size(pixels)), pixels)
end

function _backproject_pixels(sinogram::AbstractArray{T, 3}, angles, weights, geometry, μ, h₀, Δ) where T
    (N₁, N₂), Nz = _image_size(geometry), size(sinogram, 3)
    n, n_angles = size(sinogram, 1), size(sinogram, 2)
    backend = KernelAbstractions.get_backend(sinogram)
    img = similar(sinogram, (N₁, N₂, Nz))

    table = _allocate_angles(sinogram, n_angles)
    pixels_angles_kernel!(backend)(table, angles, h₀, Δ, _tie_tolerance(geometry, T), ndrange=n_angles)

    radius = geometry isa RadonCircle ? T((geometry.N - 1) ÷ 2) : nothing
    if isnothing(μ)
        μ_T, xstart = nothing, nothing
    else
        # start position of each ray and of the next one, padded in the same way as the sinogram
        position(i) = sqrt(max(zero(T), radius^2 - (h₀ + (i - 1) * Δ)^2)) + T(0.5)
        table_xstart = [_pack((position(i), position(i + 1))) for i in (1:n+2*DETECTOR_PADDING) .- DETECTOR_PADDING]
        μ_T, xstart = T(μ), copyto!(similar(sinogram, Packed{2, T}, size(table_xstart)), table_xstart)
    end
    par = PixelParameters(_center(geometry, T), radius, h₀, Δ, Int32(n), μ_T)
    pixels = _border_pixels(sinogram, par, geometry)

    K = Nz == 1 ? Val(1) : Val(SLICES_PIXELS)
    KY = Nz == 1 ? Val(4) : Val(2)
    # number of rays which can intersect a pixel
    R = abs(Δ) ≥ 1 ? Val(2) : Val(floor(Int, sqrt(2) / abs(Δ)) + 2)
    S = similar(sinogram, _packed_type(K, T), (n + 2 * DETECTOR_PADDING, n_angles))

    pack! = pixels_pack_kernel!(backend)
    kernel! = pixels_kernel!(backend, _workgroupsize(backend))
    border_kernel! = pixels_border_kernel!(backend, 64)
    for z₀ in 0:_value(K):Nz-1
        pack!(S, sinogram, weights, table, z₀, K, ndrange=size(S))
        for angle₀ in 1:ANGLES_PIXELS:n_angles
            angle₁ = min(n_angles, angle₀ + ANGLES_PIXELS - 1)
            kernel!(img, S, table, xstart, par, Int32(angle₀), Int32(angle₁), z₀, K, KY, R, 
                    ndrange=(N₁, cld(N₂, _value(KY))))
        end
        isnothing(pixels) || border_kernel!(img, S, pixels, table, par, Int32(n_angles), z₀, K, R, ndrange=length(pixels))
    end
    KernelAbstractions.synchronize(backend)
    return img
end
