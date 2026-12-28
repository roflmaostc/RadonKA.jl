# RadonKA.jl part of the comparison with other libraries, see `comparison.py`. The arrays and geometries are the same.
#
#   julia --project=benchmark -t auto benchmark/comparison.jl [cuda|amdgpu] [full] [cone]
#
# With `cone`, only the cone beam is measured.

include("common.jl")

const angles = collect(Float32, range(0, 2π, n_angles + 1)[1:end-1])
# Gaussians: amplitude, x, y, σ. Relative to the size of the image
const blobs = [(1.0, 0.1, 0.05, 0.05), (0.7, -0.2, 0.15, 0.03), (0.5, 0.05, -0.25, 0.08)]
# for the cone beam: amplitude, x, y (relative to N), z, σ (relative to Nz)
const cone_blobs = [(1.0, 0.1, 0.05, 0.1, 0.08), (0.7, -0.2, 0.15, -0.15, 0.05), (0.5, 0.05, -0.25, 0.05, 0.07)]

# Rotation around the center of the image. The other libraries have an even number of rays too
centered(n) = (1:n) .- (n + 1) / 2
center(N) = ((N + 1) / 2, (N + 1) / 2)
parallel(N) = RadonParallelRectangle(N, centered(N); center=center(N))
# distance of the source: 2N, of the detector: N 
fan(N) = RadonFlexibleRectangle(N, zeros(2N), centered(2N); center=center(N), distance=(2N, N))

# the same in 3D
cone(N, Nz) = RadonFlexibleCone((N, N, Nz), (0, 0), (centered(2N), centered(2Nz)'); center=(center(N)..., (Nz + 1) / 2), distance=(2N, N))

function phantom(N, Nz, geometry::RadonFlexibleCone)
    x, z = centered(N), reshape(centered(Nz), 1, 1, :)
    gaussian(x, x₀, σ) = Float32.(exp.(.-(x .- x₀) .^ 2 ./ (2 * (σ * Nz)^2)))
    return sum(Float32(a) .* gaussian(x, x₀ * N, σ) .* gaussian(x', y₀ * N, σ) .* gaussian(z, z₀ * Nz, σ) for (a, x₀, y₀, z₀, σ) in cone_blobs)
end
function phantom(N, Nz, geometry)
    x = centered(N)
    img = [sum(a * exp(-((x - x₀ * N)^2 + (y - y₀ * N)^2) / (2 * (σ * N)^2)) for (a, x₀, y₀, σ) in blobs) for x in x, y in x]
    return repeat(Float32.(img), 1, 1, Nz)
end

# The integral of a Gaussian along a line only depends on the distance between its center and the line
function analytical(N, geometry::RadonFlexibleCone)
    (source, detector), Nz = geometry.distance, geometry.size[3]
    height, z = geometry.out_points[1], reshape(geometry.out_points[2], 1, 1, :)
    D = source + detector
    return sum(cone_blobs) do (a, x₀, y₀, z₀, σ)
        # position relative to the source, in the rotated coordinate system
        p = source .- N .* (x₀ .* cos.(angles') .+ y₀ .* sin.(angles'))
        q, r = N .* (y₀ .* cos.(angles') .- x₀ .* sin.(angles')), Nz * z₀
        along = (p .* D .+ q .* height .+ r .* z) ./ sqrt.(D^2 .+ height .^ 2 .+ z .^ 2)
        return Float32.(a * sqrt(2π) * σ * Nz .* exp.(.-(p .^ 2 .+ q .^ 2 .+ r^2 .- along .^ 2) ./ (2 * (σ * Nz)^2)))
    end
end
function analytical(N, geometry)
    line(h, α) = sum(a * sqrt(2π) * σ * N * exp(-(h - N * (cos(α) * y₀ - sin(α) * x₀))^2 / (2 * (σ * N)^2)) for (a, x₀, y₀, σ) in blobs)
    geometry isa RadonParallelRectangle && return line.(geometry.in_height, angles')
    γ = atan.(geometry.out_height ./ sum(geometry.distance))
    return line.(geometry.distance[1] .* sin.(γ), angles' .- γ)
end

println("$n_angles angles, Float32, $(device_name())\n")
println("| Array | Geometry | Library | Radon | Backprojection | Error | Adjoint mismatch |")
println("|-------|----------|---------|-------|----------------|-------|------------------|")
cases = [(N, Nz, name, geometry) for (N, Nz) in sizes for (name, geometry) in ["parallel" => parallel(N), "fan" => fan(N)]]
"cone" in ARGS && empty!(cases)
append!(cases, [(N, Nz, "cone", cone(N, Nz)) for (N, Nz) in cone_sizes])
for (N, Nz, name, geometry) in cases
    # the cone beam has twice as many rows, but there is no reference implementation with copies
    enough_memory(N, name == "cone" ? 2Nz : Nz; copies=name == "cone" ? 5 : 12) || continue
    sinogram = Array(radon(to_device(phantom(N, Nz, geometry)), angles; geometry))
    sinogram = name == "cone" ? sinogram : sinogram[:, :, 1]
    theory = analytical(N, geometry)
    error = norm(sinogram .- theory) / norm(theory)
    sinogram = theory = nothing

    Random.seed!(0)
    x = to_device(randn(Float32, N, N, Nz))
    y = radon(x, angles; geometry)
    a = sum(y -> Float64(y)^2, y)
    b = mapreduce((x, z) -> Float64(x) * Float64(z), +, x, backproject(y, angles; geometry))
    t_radon = minimum_time(() -> radon(x, angles; geometry))
    t_backproject = minimum_time(() -> backproject(y, angles; geometry))
    @printf("| %s | %s | RadonKA.jl | %s | %s | %.1e | %.1e |\n", size_name(N, Nz), name, format(t_radon), format(t_backproject), error, abs(a - b) / a)
    x = y = nothing
    free_memory()
end
