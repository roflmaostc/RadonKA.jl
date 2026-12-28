# In-place versions, gradients, and how much of the memory bandwidth of the GPU is used.
#
#   julia --project=benchmark -t auto benchmark/features.jl [cuda|amdgpu] [full]

include("common.jl")
using DifferentiationInterface
import Enzyme, Mooncake, Zygote

const angles = collect(Float32, range(0, 2π, n_angles + 1)[1:end-1])

if use_cuda
    # macros of CUDA.jl are only available if it is loaded
    @eval allocated(f) = Base.format_bytes(CUDA.@allocated f())
elseif use_amdgpu
    @eval allocated(f) = Base.format_bytes(AMDGPU.@allocated f())
else
    allocated(f) = Base.format_bytes(@allocated f())
end

function benchmark_inplace(x)
    sinogram = radon(x, angles)
    img = similar(x)
    println("| Function | Time | Allocated memory |")
    println("|----------|------|------------------|")
    for (name, f) in ["radon" => () -> radon(x, angles), "radon!" => () -> radon!(sinogram, x, angles),
                      "backproject" => () -> backproject(sinogram, angles), "backproject!" => () -> backproject!(img, sinogram, angles)]
        t = minimum_time(f)
        println("| $name | $(format(t)) | $(allocated(f)) |")
    end
end

loss(x, y, angles) = sum(abs2, radon(x, angles) .- y)

# The ideal time is one `radon` plus one `backproject`
function benchmark_gradient(x)
    y = radon(x, angles) .+ 1
    ideal = minimum_time(() -> radon(x, angles)) + minimum_time(() -> backproject(y, angles))
    println("| Gradient of `sum(abs2, radon(x, angles) .- y)` | Time |")
    println("|------------------------------------------------|------|")
    println("| radon + backproject | $(format(ideal)) |")
    backends = Pair{String, Any}["Zygote" => AutoZygote()]
    # Mooncake does not support ROCArray
    use_amdgpu || push!(backends, "Mooncake" => AutoMooncake())
    use_gpu || push!(backends, "Enzyme" => AutoEnzyme(mode=Enzyme.Reverse, function_annotation=Enzyme.Const))
    for (name, backend) in backends
        prep = prepare_gradient(loss, backend, x, Constant(y), Constant(angles))
        t = minimum_time(() -> gradient(loss, prep, backend, x, Constant(y), Constant(angles)))
        println("| $name | $(format(t)) |")
    end
end

# Fraction of time in which the memory of the GPU (not the caches) is busy. A copy is only limited by the memory
function benchmark_memory(x)
    sinogram, img, θs = radon(x, angles), similar(x), CuArray(angles)
    query = `nvidia-smi --id=0 --query-gpu=utilization.memory,power.draw,power.limit --format=csv,noheader`
    println("| Function | Memory busy | Power, limit |")
    println("|----------|-------------|--------------|")
    for (name, f) in ["radon!" => () -> radon!(sinogram, x, θs), "backproject!" => () -> backproject!(img, sinogram, θs), "copyto!" => () -> copyto!(img, x)]
        result = ""
        t₀ = time()
        while isempty(result)
            f()
            synchronize()
            time() - t₀ > 3 && (result = readchomp(query))
        end
        busy, power = split(result, ", "; limit=2)
        println("| $name | $busy | $power |")
    end
end

let (N, Nz) = last(sizes)
    if enough_memory(N, Nz)
        x = to_device(rand(Float32, N, N, Nz))
        println("$(size_name(N, Nz)), $n_angles angles, Float32, $(device_name())\n")
        benchmark_inplace(x)
        println()
        benchmark_gradient(x)
        if use_cuda && !isnothing(Sys.which("nvidia-smi"))
            println()
            benchmark_memory(x)
        end
    end
end
