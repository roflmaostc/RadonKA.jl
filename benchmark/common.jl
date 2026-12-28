# Shared by all Julia scripts. Options of all scripts:
#   cuda    NVIDIA GPU instead of CPU
#   amdgpu  AMD GPU instead of CPU
#   full    the sizes of the documentation instead of the small ones
using RadonKA, Printf, LinearAlgebra, Random

const use_cuda = "cuda" in ARGS
const use_amdgpu = "amdgpu" in ARGS
const use_gpu = use_cuda || use_amdgpu
const full = "full" in ARGS

if use_cuda
    using CUDA
elseif use_amdgpu
    using AMDGPU
end

# (N, Nz) for arrays with the size (N, N, Nz). The same as in `comparison.py`
const sizes = full ? [(1920, 1), (512, 100)] : [(512, 1), (256, 32)]
# cone beam
const cone_sizes = full ? [(512, 100), (256, 256)] : [(128, 64)]
const n_angles = full ? 500 : 200

to_device(x) = use_cuda ? CuArray(x) : use_amdgpu ? ROCArray(x) : x
synchronize() = use_cuda ? CUDA.synchronize() : use_amdgpu ? AMDGPU.synchronize() : nothing
device_name() = use_cuda ? CUDA.name(CUDA.device()) : use_amdgpu ? AMDGPU.HIP.name(AMDGPU.device()) : "CPU with $(Threads.nthreads()) threads"
free_gpu_memory() = use_cuda ? CUDA.free_memory() : AMDGPU.free()
size_name(N, Nz) = Nz == 1 ? "($N, $N)" : "($N, $N, $Nz)"

"""
    enough_memory(N, Nz; copies=12)

`false` if the benchmark might need more than half of the free memory of the computer or the GPU.
"""
function enough_memory(N, Nz; copies=12)
    # image and sinogram of the fan beam, including copies of them, absorption and the gradients
    required = copies * sizeof(Float32) * (N^2 + 2N * n_angles) * Nz
    free = use_gpu ? min(Sys.free_memory(), free_gpu_memory()) : Sys.free_memory()
    required < free ÷ 2 && return true
    @warn "Skip $(size_name(N, Nz)): requires up to $(Base.format_bytes(required)), but only $(Base.format_bytes(free)) are free"
    return false
end

# `GC.gc()` makes sure that arrays of the previous benchmark don't pile up
function free_memory()
    GC.gc()
    use_cuda && CUDA.reclaim()
    use_amdgpu && AMDGPU.reclaim()
    return nothing
end

"""
    minimum_time(f; budget=2)

Minimum time in seconds. The first call is not considered because it includes the compilation.
"""
function minimum_time(f; budget=2)
    call() = @elapsed (f(); synchronize())
    call()
    times = [call()]
    while length(times) < 3 || (sum(times) < budget && length(times) < 50)
        # don't wait for minutes
        sum(times) > 20 && break
        push!(times, call())
    end
    return minimum(times)
end

format(t) = t < 1 ? @sprintf("%.1f ms", 1000 * t) : @sprintf("%.2f s", t)
