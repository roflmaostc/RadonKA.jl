# Creates the figures of the developer guide: `julia docs/figures/developer.jl [folder]`
# No packages are required. All rays and intersections are calculated.

using Printf

const FOLDER = isempty(ARGS) ? joinpath(@__DIR__, "..", "src", "assets") : ARGS[1]
const BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
const TEXT, GRAY, LIGHT, GRID = "#333333", "#8a8a8a", "#ededed", "#c4c4c4"

# ---------------------------------------------------------------------------------------------
# minimal SVG writer
function svg(content, name, width, height)
    io = IOBuffer()
    print(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $width $height" width="$width" height="$height" font-family="Helvetica, Arial, sans-serif">\n""")
    rect(io, 0, 0, width, height, "#ffffff")
    content(io)
    print(io, "</svg>\n")
    write(joinpath(FOLDER, name), take!(io))
end
num(x) = @sprintf("%.2f", x)
rect(io, x, y, w, h, fill; opacity=1, stroke="none", sw=1) =
    println(io, """<rect x="$(num(x))" y="$(num(y))" width="$(num(w))" height="$(num(h))" fill="$fill" fill-opacity="$(num(opacity))" stroke="$stroke" stroke-width="$sw"/>""")
line(io, x₁, y₁, x₂, y₂, color=TEXT; sw=1.5, dash="", cap="butt", opacity=1) =
    println(io, """<line x1="$(num(x₁))" y1="$(num(y₁))" x2="$(num(x₂))" y2="$(num(y₂))" stroke="$color" stroke-width="$sw" stroke-dasharray="$dash" stroke-linecap="$cap" stroke-opacity="$(num(opacity))"/>""")
polyline(io, points, color=TEXT; sw=2, dash="") =
    println(io, """<polyline points="$(join((num(x) * "," * num(y) for (x, y) in points), " "))" fill="none" stroke="$color" stroke-width="$sw" stroke-dasharray="$dash" stroke-linejoin="round"/>""")
circle(io, x, y, r, fill; stroke="none", sw=1) =
    println(io, """<circle cx="$(num(x))" cy="$(num(y))" r="$(num(r))" fill="$fill" stroke="$stroke" stroke-width="$sw"/>""")
# a white outline keeps the text readable on top of lines
function label(io, x, y, s, color=TEXT; size=13, anchor="middle", weight="normal", halo=false)
    outline = halo ? """ stroke="#ffffff" stroke-width="4" paint-order="stroke" stroke-linejoin="round" """ : ""
    println(io, """<text x="$(num(x))" y="$(num(y))" font-size="$size" fill="$color" text-anchor="$anchor" font-weight="$weight"$outline>$s</text>""")
end
title(io, x, y, s) = label(io, x, y, s; size=14, anchor="start", weight="bold")
function arrow(io, x₁, y₁, x₂, y₂, color=TEXT; sw=2, head=8)
    d = hypot(x₂ - x₁, y₂ - y₁)
    ex, ey = (x₂ - x₁) / d, (y₂ - y₁) / d
    bx, by = x₂ - head * ex, y₂ - head * ey
    line(io, x₁, y₁, bx, by, color; sw)
    w = head / 2
    println(io, """<polygon points="$(num(x₂)),$(num(y₂)) $(num(bx - w * ey)),$(num(by + w * ex)) $(num(bx + w * ey)),$(num(by - w * ex))" fill="$color"/>""")
end

# ---------------------------------------------------------------------------------------------
# geometry
"""Range of `t` where the line `x + t * d` is within the box"""
function clip(x, d, lo, hi)
    a, b = -Inf, Inf
    for k in eachindex(x)
        if iszero(d[k])
            lo[k] ≤ x[k] < hi[k] || return 0.0, 0.0
        else
            t = minmax((lo[k] - x[k]) / d[k], (hi[k] - x[k]) / d[k])
            a, b = max(a, t[1]), min(b, t[2])
        end
    end
    return a < b ? (a, b) : (0.0, 0.0)
end
# pixel (i, j) covers [i - 1/2, i + 1/2] × [j - 1/2, j + 1/2]
clip_pixel(x, d, i, j) = clip(x, d, (i - 0.5, j - 0.5), (i + 0.5, j + 0.5))

# maps the coordinates of an image to the figure. The first dimension points to the right, the second one upwards
struct Panel
    x::Float64
    y::Float64
    scale::Float64
    height::Float64
end
Panel(x, y, scale, n::Integer) = Panel(x, y, scale, Float64(scale * n))
(p::Panel)(x, y) = p.x + (x - 0.5) * p.scale, p.y + p.height - (y - 0.5) * p.scale
pixel(io, p::Panel, i, j, fill; kwargs...) = ((x, y) = p(i - 0.5, j + 0.5); rect(io, x, y, p.scale, p.scale, fill; kwargs...))
segment(io, p::Panel, a, b, color=TEXT; kwargs...) = line(io, p(a...)..., p(b...)..., color; kwargs...)
function grid(io, p::Panel, N₁, N₂; color=GRID, sw=1)
    foreach(i -> segment(io, p, (i + 0.5, 0.5), (i + 0.5, N₂ + 0.5), color; sw), 0:N₁)
    foreach(j -> segment(io, p, (0.5, j + 0.5), (N₁ + 0.5, j + 0.5), color; sw), 0:N₂)
end
at(x, d, t) = x .+ t .* d

# ---------------------------------------------------------------------------------------------
# 1. A ray in steps of one pixel along the dominant axis
svg("dev_ray.svg", 720, 330) do io
    N₁, N₂, α = 9, 5, deg2rad(19)
    p = Panel(20, 34, 48, N₂)
    x, d = (0.5, 1.28), (cos(α), sin(α))
    ta, tb = clip(x, d, (0.5, 0.5), (N₁ + 0.5, N₂ + 0.5))
    title(io, 20, 20, "Intersection length of a ray with each pixel")
    for i in 1:N₁
        foreach(j -> pixel(io, p, i, j, isodd(i) ? "#f5f5f5" : "#ffffff"), 1:N₂)
    end
    lengths = [((a, b) = clip_pixel(x, d, i, j); b - a) for i in 1:N₁, j in 1:N₂]
    for I in CartesianIndices(lengths)
        lengths[I] > 0 && pixel(io, p, Tuple(I)..., BLUE; opacity=0.55 * lengths[I])
    end
    grid(io, p, N₁, N₂)
    segment(io, p, at(x, d, ta), at(x, d, tb); sw=2.5)
    for I in CartesianIndices(lengths)
        lengths[I] > 0 || continue
        i, j = Tuple(I)
        # the corner with the largest distance to the ray
        corners = [(i + a, j + b) for a in (-0.22, 0.22), b in (-0.34, 0.34)]
        distance(c) = abs((c[1] - x[1]) * d[2] - (c[2] - x[2]) * d[1])
        cx, cy = p(corners[argmax(distance.(corners))]...)
        label(io, cx, cy + 4, @sprintf("%.2f", lengths[I]); size=11)
    end
    for i in 1:N₁
        label(io, p(i, 0)[1], p(0, 0.5)[2] + 17, "$(i - 1)", GRAY; size=12)
    end
    label(io, p(5, 0)[1], p(0, 0.5)[2] + 35, "slab along the dominant axis")

    # zoom into the slab with the index `i`
    i = findfirst(i -> count(>(0.2), lengths[i, :]) == 2, 2:N₁-1) + 1
    j = findfirst(>(0), lengths[i, :])
    q = Panel(520, 74, 108, 2)
    title(io, 500, 20, "One slab: at most two pixels")
    shifted(point) = (point[1] - i + 1, point[2] - j + 1)
    for (k, color) in ((0, BLUE), (1, ORANGE))
        pixel(io, q, 1, 1 + k, color; opacity=0.12, stroke=GRID)
        a, b = clip_pixel(x, d, i, j + k)
        segment(io, q, shifted(at(x, d, a)), shifted(at(x, d, b)), color; sw=5)
        mx, my = q(shifted(at(x, d, (a + b) / 2))...)
        label(io, mx + (k == 0 ? 6 : -6), my + (k == 0 ? 26 : -18), k == 0 ? "wlo · ℓ" : "whi · ℓ", color; size=14, weight="bold")
    end
    before, after = shifted(at(x, d, ta + (i - 1 - 0.25) / d[1])), shifted(at(x, d, ta + (i + 0.17) / d[1]))
    segment(io, q, before, (0.5, before[2] + (0.5 - before[1]) * d[2] / d[1]); sw=2)
    segment(io, q, (1.5, before[2] + (1.5 - before[1]) * d[2] / d[1]), after; sw=2)
    label(io, q(1, 0)[1], q(0, 0.5)[2] + 17, "wlo + whi = 1", TEXT)
    label(io, q(1.56, 1)[1], q(0, 1)[2] + 4, "pixel i", GRAY; anchor="start", size=12)
    label(io, q(1.56, 1)[1], q(0, 2.1)[2] + 4, "pixel i + 1", GRAY; anchor="start", size=12)
end

# ---------------------------------------------------------------------------------------------
# 2. The two copies of the image
svg("dev_copies.svg", 720, 372) do io
    N = 8
    # rays of two angles. The dominant axis of the blue ones is the second dimension, and the first one for the orange ones
    bundles = [(BLUE, (0.20, 1.0), [(1.75 + k, 0.5) for k in 0:3]), (ORANGE, (1.0, 0.18), [(0.5, 3.05 + k) for k in 0:3])]
    slab_blue, slab_orange = 2, 7
    function rays(io, p, bundle, transposed)
        color, d, starts = bundle
        for x in starts
            a, b = clip(x, d, (0.5, 0.5), (N + 0.5, N + 0.5))
            f = transposed ? reverse : identity
            segment(io, p, f(at(x, d, a)), f(at(x, d, b)), color; sw=2)
        end
    end
    touched((_, d, starts), i, j) = any(x -> (c = clip_pixel(x, d, i, j); c[2] - c[1] > 1e-6), starts)
    function numbers(io, p, highlighted)
        for i in 1:N, j in 1:N
            x, y = p(i, j)
            is = (i, j) in highlighted
            label(io, x, y + 4, "$(i + (j - 1) * N)", is ? TEXT : "#a0a0a0"; size=11, weight=is ? "bold" : "normal", halo=is)
        end
    end
    blue = [(i, slab_blue) for i in 1:N if touched(bundles[1], i, slab_blue)]
    orange = [(slab_orange, j) for j in 1:N if touched(bundles[2], slab_orange, j)]

    p = Panel(20, 34, 36, N)
    title(io, 20, 20, "Normal copy")
    foreach(I -> pixel(io, p, I..., BLUE; opacity=0.25), blue)
    foreach(I -> pixel(io, p, I..., ORANGE; opacity=0.25), orange)
    grid(io, p, N, N)
    foreach(b -> rays(io, p, b, false), bundles)
    numbers(io, p, [blue; orange])
    label(io, p(4.5, 0)[1], p(0, 0.5)[2] + 18, "first dimension", GRAY; size=12)
    label(io, p(4.5, 0)[1], p(0, 0.5)[2] + 38, "one slab: blue contiguous, orange not")

    q = Panel(400, 34, 36, N)
    title(io, 400, 20, "Transposed copy")
    foreach(I -> pixel(io, q, reverse(I)..., ORANGE; opacity=0.25), orange)
    grid(io, q, N, N)
    rays(io, q, bundles[2], true)
    numbers(io, q, reverse.(orange))
    label(io, q(4.5, 0)[1], q(0, 0.5)[2] + 18, "second dimension", GRAY; size=12)
    label(io, q(4.5, 0)[1], q(0, 0.5)[2] + 38, "the same slab is contiguous")
end

# ---------------------------------------------------------------------------------------------
# 3. Bands
svg("dev_bands.svg", 720, 366) do io
    N, band = 1024, 256
    size = 280
    colors = (BLUE, AQUA, ORANGE, GRAY)
    for (panel, (x₀, α, name)) in enumerate(((20, 12, "Rays from the left"), (400, 192, "Another angle: rays from the right")))
        title(io, x₀, 20, name)
        tofig(x, y) = x₀ + (x + N / 2) / N * size, 34 + size - (y + N / 2) / N * size
        d = (cosd(α), sind(α))
        for h in range(-420, 420, 13)
            x = (-h * d[2], h * d[1])
            for k in 1:4
                # the bands are counted in marching direction
                index = d[1] > 0 ? k : 5 - k
                lo, hi = -N / 2 + (index - 1) * band, -N / 2 + index * band
                a, b = clip(x, d, (lo, -N / 2), (hi, N / 2))
                a < b && line(io, tofig(at(x, d, a)...)..., tofig(at(x, d, b)...)..., colors[k]; sw=2.5)
            end
        end
        for index in 0:4
            x, _ = tofig(-N / 2 + index * band, 0)
            line(io, x, 34, x, 34 + size, TEXT; sw=index in (0, 4) ? 1 : 1.5, dash=index in (0, 4) ? "" : "5 4")
        end
        line(io, x₀, 34, x₀ + size, 34; sw=1)
        line(io, x₀, 34 + size, x₀ + size, 34 + size; sw=1)
        for k in 1:4
            index = d[1] > 0 ? k : 5 - k
            label(io, x₀ + (index - 0.5) * size / 4, 34 + size + 18, "$k", colors[k]; weight="bold", size=14)
        end
        label(io, x₀ + size / 2, 34 + size + 38, "order of the bands, 256 slabs each", TEXT)
    end
end

# ---------------------------------------------------------------------------------------------
# 4. Pixel driven: length of a parallel ray as a function of its distance to the pixel
svg("dev_trapezoid.svg", 720, 318) do io
    α = 27
    d = (cosd(α), sind(α))
    p = Panel(70, 62, 170, 1)
    title(io, 20, 20, "Parallel rays and one pixel")
    pixel(io, p, 1, 1, LIGHT; stroke=GRAY)
    ray(δ) = (1 - δ * d[2], 1 + δ * d[1])
    for δ in (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75)
        x = ray(δ)
        a, b = clip_pixel(x, d, 1, 1)
        segment(io, p, at.(Ref(x), Ref(d), clip(x, d, (0.32, 0.38), (1.68, 1.62)))..., GRID; sw=1.5)
        a < b && segment(io, p, at(x, d, a), at(x, d, b), BLUE; sw=4)
    end
    circle(io, p(1, 1)..., 4, TEXT)
    label(io, p(1, 1)[1], 304, "distance between the rays: 1/4 pixel")

    x₀, y₀, w, h = 400, 256, 280, 190
    title(io, 380, 20, "Length within the pixel")
    X(δ) = x₀ + (δ + 0.9) / 1.8 * w
    Y(ℓ) = y₀ - ℓ / 1.5 * h
    for ℓ in 0:0.5:1.5
        line(io, x₀, Y(ℓ), x₀ + w, Y(ℓ), LIGHT; sw=1)
        label(io, x₀ - 8, Y(ℓ) + 4, "$ℓ", GRAY; size=12, anchor="end")
    end
    for δ in -0.5:0.5:0.5
        label(io, X(δ), y₀ + 17, "$δ", GRAY; size=12)
    end
    label(io, x₀ + w / 2, y₀ + 38, "distance of the ray to the center of the pixel")
    for (angle, color) in ((0, ORANGE), (45, AQUA), (α, BLUE))
        e = (cosd(angle), sind(angle))
        points = map(range(-0.9, 0.9, 361)) do δ
            a, b = clip_pixel((1 - δ * e[2], 1 + δ * e[1]), e, 1, 1)
            X(δ), Y(b - a)
        end
        polyline(io, points, color; sw=2.5)
    end
    label(io, X(0.02), Y(1.42) - 8, "45°", AQUA; size=13, weight="bold", anchor="start")
    label(io, X(0.31), Y(1.12) - 4, "27°", BLUE; size=13, weight="bold", anchor="start")
    label(io, X(0.52), Y(0.9) , "0°", ORANGE; size=13, weight="bold", anchor="start")
end

# ---------------------------------------------------------------------------------------------
# 5. Lookup table for arbitrary rays. The same algorithm as `flexible_lookup_kernel!`
"""Groups of contiguous rays `v = A + B * u` which are close to the cell at (u, v)"""
function ray_groups(lines, u, v)
    margin = 2 * 0.7072 + 0.01
    groups = Vector{UnitRange{Int}}()
    for (i, (A, B)) in enumerate(lines)
        abs(A + B * u - v) ≤ margin * sqrt(1 + B^2) || continue
        if !isempty(groups) && i ≤ last(groups[end]) + 2
            groups[end] = first(groups[end]):i
        else
            push!(groups, i:i)
        end
    end
    return groups
end

svg("dev_lookup.svg", 720, 382) do io
    # parallel rays which are refracted at a cylindrical vial with the refractive index 1.5
    r, n = 60, 1.5
    in_height = -(r - 1):1.0:(r - 1)
    exit_height(h) = (α = asin(h / r); β = asin(h / r / n); r * sin(α - 2 * (α - β)))
    lines = map(in_height) do h
        hout = exit_height(h)
        ustart, ugoal = sqrt(r^2 - h^2), -sqrt(r^2 - hout^2)
        B = (h - hout) / (ustart - ugoal)
        (h - B * ustart, B)
    end
    # only the region where the rays leave the vial
    size, n_cells, u₀, v₀ = 290, 30, -61.5, -3.5
    cell = size / n_cells
    # a cell with two groups
    cu, cv = -54, 8
    groups = ray_groups(lines, cu, cv)
    @assert length(groups) == 2
    for (panel, x₀) in enumerate((20, 400))
        X(u) = x₀ + (u - u₀) * cell
        Y(v) = 34 + size - (v - v₀) * cell
        title(io, x₀, 20, panel == 1 ? "Rays in the rotated coordinates (u, v)" : "Groups of rays per cell")
        if panel == 2
            for u in ceil(Int, u₀):floor(Int, u₀ + n_cells), v in ceil(Int, v₀):floor(Int, v₀ + n_cells)
                u^2 + v^2 ≤ r^2 || continue
                k = length(ray_groups(lines, u, v))
                rect(io, X(u - 0.5), Y(v + 0.5), cell, cell, ("#ffffff", "#dbe8f8", BLUE)[k + 1]; stroke=GRID, sw=0.5)
            end
        else
            for pass in 1:2, (i, (A, B)) in enumerate(lines)
                g = findfirst(group -> i in group, groups)
                isnothing(g) == (pass == 1) || continue
                # the part of the ray within the circle and the panel
                a, b = clip((0.0, A), (1.0, B), (u₀, v₀), (u₀ + n_cells, v₀ + n_cells))
                a = max(a, -sqrt(r^2 - exit_height(in_height[i])^2))
                a < b && line(io, X(a), Y(A + B * a), X(b), Y(A + B * b), pass == 1 ? "#b0b0b0" : g == 1 ? BLUE : ORANGE; sw=pass == 1 ? 1 : 2)
            end
        end
        vial = [(X(-sqrt(r^2 - v^2)), Y(v)) for v in range(v₀, v₀ + n_cells, 100)]
        polyline(io, vial, TEXT; sw=1.5)
        rect(io, X(cu - 0.5), Y(cv + 0.5), cell, cell, "none"; stroke=panel == 1 ? TEXT : ORANGE, sw=2.5)
        rect(io, x₀, 34, size, size, "none"; stroke=GRID)
    end
    y = 34 + size
    arrow(io, 120, y + 13, 60, y + 13, GRAY)
    label(io, 128, y + 17, "direction of the rays", GRAY; size=12, anchor="start")
    label(io, 20 + size / 2, y + 40, "marked cell: rays $(first(groups[1])):$(last(groups[1])) and $(first(groups[2])):$(last(groups[2]))")
    for (x, color, name) in ((470, "#ffffff", "0"), (530, "#dbe8f8", "1"), (590, BLUE, "2"))
        rect(io, x, y + 10, 14, 14, color; stroke=GRID)
        label(io, x + 21, y + 22, name; anchor="start")
    end
end

# ---------------------------------------------------------------------------------------------
# 6. Cone beams
svg("dev_cone.svg", 720, 366) do io
    N₁, Nz = 12, 6
    p = Panel(20, 60, 32, Nz)
    h = 0.27
    x, d = (0.5, 1.72), (1.0, h)
    title(io, 20, 20, "radon: runs within the same slice")
    slices = [[k for k in 1:Nz if ((a, b) = clip_pixel(x, d, i, k); b - a > 1e-9)] for i in 1:N₁]
    for i in 1:N₁, k in slices[i]
        pixel(io, p, i, k, length(slices[i]) == 1 ? BLUE : ORANGE; opacity=0.3)
    end
    grid(io, p, N₁, Nz)
    _, tb = clip(x, d, (0.5, 0.5), (N₁ + 0.5, Nz + 0.5))
    segment(io, p, x, at(x, d, tb); sw=2.5)
    label(io, p(6.5, 0)[1], p(0, 0.5)[2] + 18, "slab along the dominant axis", GRAY; size=12)
    label(io, p(0.5, 0)[1], p(0, Nz + 0.5)[2] - 9, "z", GRAY; size=12, anchor="start")
    for (row, color, name) in ((0, BLUE, "same steps as for an image"), (1, ORANGE, "the ray changes the slice"))
        y = p(0, 0.5)[2] + 46 + 22 * row
        rect(io, 24, y - 11, 14, 14, color; opacity=0.3, stroke=GRID)
        label(io, 46, y + 1, name; anchor="start")
    end

    # column of voxels above the pixel (x, y). The rays are straight lines which cross it between two positions u
    x₀, width, voxel, top = 500, 120, 62, 46
    title(io, 440, 20, "backproject: one column of voxels")
    n_voxels = 4
    Y(z) = top + (n_voxels - z) * voxel
    # height at the center of the interval, and the change over the full interval
    rays = [(-0.12 + 0.43 * k, 0.05 * (k - 2)) for k in 0:9]
    boundary = 2
    crossing = [minmax(z - s / 2, z + s / 2) for (z, s) in rays]
    k_crossing = findfirst(((a, b),) -> a < boundary < b, crossing)
    for (k, (z, s)) in enumerate(rays)
        color = k == k_crossing ? ORANGE : z < boundary ? BLUE : GRID
        a, b = clip((0.0, z), (1.0, s), (-0.5, 0.0), (0.5, Float64(n_voxels)))
        a < b && line(io, x₀ + (a + 0.5) * width, Y(z + a * s), x₀ + (b + 0.5) * width, Y(z + b * s), color; sw=2.5)
    end
    for z in 0:n_voxels
        z == boundary || line(io, x₀, Y(z), x₀ + width, Y(z), GRAY; sw=1)
    end
    line(io, x₀, Y(0), x₀, Y(n_voxels), GRAY; sw=1)
    line(io, x₀ + width, Y(0), x₀ + width, Y(n_voxels), GRAY; sw=1)
    line(io, x₀ - 14, Y(boundary), x₀ + width + 14, Y(boundary), TEXT; sw=2, dash="6 4")
    label(io, x₀ - 20, Y(boundary) + 4, "boundary", TEXT; anchor="end")
    label(io, x₀ + width + 18, Y(1) + 4, "sum", BLUE; anchor="start", weight="bold")
    label(io, x₀ + width + 18, Y(boundary) + 4, "fraction", ORANGE; anchor="start", weight="bold")
    label(io, x₀ + width / 2, Y(0) + 18, "position u", GRAY; size=12)
    label(io, x₀ + width / 2, Y(0) + 46, "below the boundary: sum of the blue rays")
    label(io, x₀ + width / 2, Y(0) + 64, "+ fraction of the orange one")
end
