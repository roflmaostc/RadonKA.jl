# Compares `radon` and `backproject` with the straightforward reference implementation in `src/reference.jl`.
# Prints Markdown tables.
#
#   julia --project -t auto benchmark/benchmark.jl         # CPU
#   julia --project benchmark/benchmark.jl cuda            # requires CUDA.jl in the environment
#
# Add `quick` for smaller arrays.

using RadonKA, Printf

const use_cuda = "cuda" in ARGS
const quick = "quick" in ARGS

if use_cuda
    using CUDA
end

to_device(x) = use_cuda ? CuArray(x) : x
synchronize() = use_cuda ? CUDA.synchronize() : nothing

"""
    minimum_time(f)

Minimum time in seconds. The first call is not considered because it includes the compilation.
"""
function minimum_time(f)
    call() = @elapsed (f(); synchronize())
    call()
    t = call()
    for _ in 1:clamp(ceil(Int, 1 / t), 1, 20)
        t = min(t, call())
    end
    return t
end

format(t) = t < 1 ? @sprintf("%.3gms", 1000 * t) : @sprintf("%.3gs", t)
format(t_old, t_new) = "$(format(t_old)) → $(format(t_new)) ($(@sprintf("%.2g", t_old / t_new))x)"

function geometries(N)
    r = (N - 1) ÷ 2
    return ["RadonParallelCircle" => RadonParallelCircle(N, -r:r),
            "RadonFlexibleCircle" => RadonFlexibleCircle(N, -r:r, 0.5 .* (-r:r)),
            "RadonFlexibleCircle, crossing rays" => RadonFlexibleCircle(N, -r:r, 0.5 .* (r:-1:-r)),
            "RadonParallelRectangle" => RadonParallelRectangle(N, -r:r),
            "RadonFlexibleRectangle" => RadonFlexibleRectangle(N, -r:r, 0.5 .* (-r:r))]
end

function benchmark(N, Nz, n_angles)
    println("\n($N, $N, $Nz), $n_angles angles, Float32, ", use_cuda ? CUDA.name(CUDA.device()) : "CPU with $(Threads.nthreads()) threads", "\n")
    println("| Geometry | `μ` | Radon | Backprojection |")
    println("|----------|-----|-------|----------------|")
    x = to_device(rand(Float32, N, N, Nz))
    angles = to_device(collect(range(0f0, 2f0π, n_angles)))
    μ_array = to_device(fill(1f-3, N, N, Nz))
    for (name, geometry) in geometries(N), (name_μ, μ) in ["-" => nothing, "constant" => 1f-3, "array" => μ_array]
        y = radon(x, angles; geometry, μ)
        t_radon = minimum_time(() -> radon(x, angles; geometry, μ))
        t_backproject = minimum_time(() -> backproject(y, angles; geometry, μ))
        # the reference only supports circles
        if geometry isa RadonKA.RadonCircle
            t_radon_reference = minimum_time(() -> RadonKA._radon_reference(x, angles, geometry, μ))
            t_backproject_reference = minimum_time(() -> RadonKA._backproject_reference(y, angles, geometry, μ))
            println("| $name | $name_μ | $(format(t_radon_reference, t_radon)) | $(format(t_backproject_reference, t_backproject)) |")
        else
            println("| $name | $name_μ | $(format(t_radon)) | $(format(t_backproject)) |")
        end
    end
end

for (N, Nz, n_angles) in (quick ? [(256, 1, 100), (128, 32, 100)] : [(1920, 1, 500), (512, 100, 500)])
    benchmark(N, Nz, n_angles)
end
