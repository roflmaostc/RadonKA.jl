# Independent brute force implementation for the rectangular geometries. It shares no code with the package.
# Each ray is clipped with each pixel, which results in the matrix of the linear operator.

# two points on each ray in the coordinate system of the detector
_points(g::RadonParallelRectangle, i) = (1.0, g.in_height[i]), (-1.0, g.in_height[i])
_points(g::RadonFlexibleRectangle, i) = (g.distance[1], g.in_height[i]), (-g.distance[2], g.out_height[i])

# Range [a, b] of the line x + t * d which is within the box. d has the length 1
function _clip(x, d, lo, hi)
    a, b = -Inf, Inf
    for k in 1:2
        if d[k] == 0
            # rays on a grid line belong to the pixel with the higher index
            lo[k] ≤ x[k] < hi[k] || return 0.0, 0.0
        else
            t = minmax((lo[k] - x[k]) / d[k], (hi[k] - x[k]) / d[k])
            a, b = max(a, t[1]), min(b, t[2])
        end
    end
    return a < b ? (a, b) : (0.0, 0.0)
end

"""
    oracle_matrix(geometry, angles, μ)

Matrix `A` with `vec(radon(img, angles)) = A * vec(img)` for a single slice. `μ` is `nothing`, a number or a matrix.
"""
function oracle_matrix(geometry, angles, μ)
    N₁, N₂ = geometry.size
    n = length(geometry.in_height)
    A = zeros(n, length(angles), N₁, N₂)
    # avoid rounding errors for multiples of π/2
    rotate(α, (u, v)) = (u * cospi(α / π) - v * sinpi(α / π), u * sinpi(α / π) + v * cospi(α / π))
    for (iangle, α) in enumerate(angles), i in 1:n
        first_point, second_point = rotate.(α, _points(geometry, i))
        x = first_point .+ geometry.center
        d = (second_point .- first_point) ./ hypot((second_point .- first_point)...)
        ranges = [_clip(x, d, (j₁, j₂) .- 0.5, (j₁, j₂) .+ 0.5) for j₁ in 1:N₁, j₂ in 1:N₂]
        entrance, _ = _clip(x, d, (0.5, 0.5), (N₁, N₂) .+ 0.5)
        absorption = 0.0
        # follow the ray
        for j in sort(filter(j -> ranges[j][2] > ranges[j][1], CartesianIndices(ranges)), by=j -> sum(ranges[j]))
            a, b = ranges[j]
            absorption = μ isa AbstractArray ? absorption + μ[j] * (b - a) : (isnothing(μ) ? 0 : μ) * (b - entrance)
            A[i, iangle, j] = geometry.weights[i] * (b - a) * exp(-absorption)
        end
    end
    return reshape(A, n * length(angles), N₁ * N₂)
end
