# RadonKA.jl part of the comparison with other libraries, see `comparison.py`. The arrays and geometries are the same.
#
#   julia --project -t auto benchmark/comparison.jl        # CPU
#   julia --project benchmark/comparison.jl cuda           # requires CUDA.jl in the environment

using RadonKA, Printf, LinearAlgebra, Random

const use_cuda = "cuda" in ARGS
if use_cuda
    using CUDA
end
to_device(x) = use_cuda ? CuArray(x) : x
synchronize() = use_cuda ? CUDA.synchronize() : nothing

const n_angles = 500
const angles = collect(Float32, range(0, 2π, n_angles + 1)[1:end-1])
# Gaussians: amplitude, x, y, σ. Relative to the size of the image
const blobs = [(1.0, 0.1, 0.05, 0.05), (0.7, -0.2, 0.15, 0.03), (0.5, 0.05, -0.25, 0.08)]

# Rotation around the center of the image. The other libraries have an even number of rays too
centered(n) = (1:n) .- (n + 1) / 2
center(N) = ((N + 1) / 2, (N + 1) / 2)
parallel(N) = RadonParallelRectangle(N, centered(N); center=center(N))
# distance of the source: 2N, of the detector: N 
fan(N) = RadonFlexibleRectangle(N, zeros(2N), centered(2N); center=center(N), distance=(2N, N))

function phantom(N, Nz)
    x = centered(N)
    img = [sum(a * exp(-((x - x₀ * N)^2 + (y - y₀ * N)^2) / (2 * (σ * N)^2)) for (a, x₀, y₀, σ) in blobs) for x in x, y in x]
    return repeat(Float32.(img), 1, 1, Nz)
end

function analytical(N, geometry)
    line(h, α) = sum(a * sqrt(2π) * σ * N * exp(-(h - N * (cos(α) * y₀ - sin(α) * x₀))^2 / (2 * (σ * N)^2)) for (a, x₀, y₀, σ) in blobs)
    geometry isa RadonParallelRectangle && return line.(geometry.in_height, angles')
    γ = atan.(geometry.out_height ./ sum(geometry.distance))
    return line.(geometry.distance[1] .* sin.(γ), angles' .- γ)
end

function minimum_time(f; budget=5)
    call() = @elapsed (f(); synchronize())
    call()
    times = [call()]
    while length(times) < 3 || (sum(times) < budget && length(times) < 50)
        push!(times, call())
    end
    return minimum(times)
end

format(t) = t < 1 ? @sprintf("%.1fms", 1000 * t) : @sprintf("%.2fs", t)

println("| Array | Geometry | Library | Radon | Backprojection | Error | Adjoint mismatch |")
println("|-------|----------|---------|-------|----------------|-------|------------------|")
for (N, Nz) in [(1920, 1), (512, 100)], (name, geometry) in ["parallel" => parallel(N), "fan" => fan(N)]
    sinogram = Array(radon(to_device(phantom(N, Nz)), angles; geometry))[:, :, 1]
    theory = analytical(N, geometry)
    error = norm(sinogram .- theory) / norm(theory)

    Random.seed!(0)
    x = to_device(randn(Float32, N, N, Nz))
    y = radon(x, angles; geometry)
    a = sum(abs2, Float64.(y))
    b = sum(Float64.(x) .* backproject(y, angles; geometry))
    t_radon = minimum_time(() -> radon(x, angles; geometry))
    t_backproject = minimum_time(() -> backproject(y, angles; geometry))
    array = Nz == 1 ? "($N, $N)" : "($N, $N, $Nz)"
    @printf("| %s | %s | RadonKA.jl | %s | %s | %.1e | %.1e |\n", array, name, format(t_radon), format(t_backproject), error, abs(a - b) / a)
end
