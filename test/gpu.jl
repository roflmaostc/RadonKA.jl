# `JLArray` behaves like an array on a GPU but doesn't require one: It fails if single elements are accessed outside of kernels.
# Therefore, the methods which are only used for GPUs are tested without a GPU.
# 
# To test CUDA too, run the tests in an environment with CUDA.jl and set `ENV["RADONKA_TEST_CUDA"] = "true"`.

JLArrays.allowscalar(false)
KernelAbstractions = RadonKA.KernelAbstractions
if !hasmethod(KernelAbstractions.synchronize, Tuple{JLBackend})
    KernelAbstractions.synchronize(::JLBackend) = nothing
end

# The memory of a JLArray is only aligned to 16 bytes, which isn't sufficient for tuples of 4 Float64. 
# With older versions of Julia it's only 8 bytes.
array_types = VERSION ≥ v"1.11" ? Any[(JLArray, Float32, 1e-3)] : Any[]
if get(ENV, "RADONKA_TEST_CUDA", "false") == "true"
    using CUDA
    CUDA.allowscalar(false)
    push!(array_types, (CuArray, Float32, 1e-3), (CuArray, Float64, 1e-8))
end

@testset "GPU arrays: $A{$T}" for (A, T, rtol) in array_types
    # the method depends on the number of rays and slices
    for (N, Nz, n_angles) in [(30, 2, 80), (101, 1, 3), (101, 1, 80), (101, 5, 80), (260, 1, 80)]
        r = (N - 1) ÷ 2
        angles = collect(T, range(0.1, 6, n_angles))
        x = rand(T, N, N, Nz)
        for geometry in [RadonParallelCircle(N, -r:r), 
                         RadonParallelCircle(N, [-3.2, 1.7]),
                         RadonFlexibleCircle(N, -r:r, 0.5 .* (-r:r)), 
                         RadonFlexibleCircle(N, -r:r, 0.5 .* (r:-1:-r)),
                         RadonParallelRectangle(N), 
                         RadonFlexibleRectangle(N, zeros(N), 2 .* (1:N) .- N, distance=2N)], 
            μ in [nothing, T(0.01), T(0.01) .* x]

            sinogram = radon(x, angles; geometry, μ)
            img = backproject(sinogram, angles; geometry, μ)
            μ_A = μ isa AbstractArray ? A(μ) : μ

            sinogram_A = radon(A(x), angles; geometry, μ=μ_A)
            @test sinogram_A isa A{T, 3}
            @test Array(sinogram_A) ≈ sinogram rtol=rtol
            # angles can be on the GPU too
            img_A = backproject(sinogram_A, A(angles); geometry, μ=μ_A)
            @test img_A isa A{T, 3}
            @test Array(img_A) ≈ img rtol=rtol
            # in-place
            @test radon!(fill!(similar(sinogram_A), NaN), A(x), angles; geometry, μ=μ_A) ≈ sinogram_A
            @test backproject!(fill!(similar(img_A), NaN), sinogram_A, angles; geometry, μ=μ_A) ≈ img_A
        end
    end

    @testset "Different sizes, heights on the device" begin
        x = rand(T, 120, 150)
        angles = T.(range(0.1, 6, 70))
        geometry = RadonParallelRectangle((120, 150), -90:90)
        geometry_A = RadonParallelRectangle((120, 150), A(collect(T, -90:90)), A(ones(T, 181)))
        sinogram_A = radon(A(x), A(angles); geometry=geometry_A)
        @test Array(sinogram_A) ≈ radon(x, angles; geometry) rtol=1e-3
        @test Array(backproject(sinogram_A, A(angles); geometry=geometry_A)) ≈ backproject(Array(sinogram_A), angles; geometry) rtol=1e-3
        # The size is not a multiple of the workgroups, and rays cross each other. A vector of 16 slices requires aligned memory
        for sz in [(101, 130), (103, 101)], Nz in (A === JLArray ? (6,) : (6, 18)), in_height in [-80:80, 80:-1:-80]
            x = rand(T, sz..., Nz)
            geometry = RadonFlexibleRectangle(sz, in_height, 0.3 .* (-80:80))
            sinogram = radon(x, angles; geometry)
            sinogram_A = radon(A(x), angles; geometry)
            @test Array(sinogram_A) ≈ sinogram rtol=1e-3
            @test Array(backproject(sinogram_A, angles; geometry)) ≈ backproject(sinogram, angles; geometry) rtol=1e-3
        end
    end

    @testset "Cone beams" begin
        # all methods, see `cone.jl`. The number of slices and rays is not a multiple of the workgroups
        for (sz, n_angles) in [((30, 34, 37), 3), ((41, 35, 5), 35)]
            angles = collect(T, range(0.1, 6, n_angles))
            height, z = -40:39, (-30:28)'
            for geometry in [RadonFlexibleCone(sz, (0, 0), (height, z), distance=(100, 50)),
                             # rays along the grid, and a fine sampling
                             RadonFlexibleCone(sz, (height, z), (height, z), rand(80)), 
                             RadonFlexibleCone(sz, (0, 0), (height, 0.4 .* z), distance=(30, 30)),
                             RadonFlexibleCone(sz, (60 .* rand(33, 9) .- 30, 90 .* rand(33, 9) .- 45), 
                                               (60 .* rand(33, 9) .- 30, 90 .* rand(33, 9) .- 45), rand(33, 9))],
                μ in [nothing, T(0.01), T(0.01) .* rand(T, sz)]

                x = rand(T, sz)
                sinogram = radon(x, angles; geometry, μ)
                img = backproject(sinogram, angles; geometry, μ)
                μ_A = μ isa AbstractArray ? A(μ) : μ
                sinogram_A = radon(A(x), A(angles); geometry, μ=μ_A)
                @test sinogram_A isa A{T, 3}
                @test Array(sinogram_A) ≈ sinogram rtol=rtol
                img_A = backproject(sinogram_A, angles; geometry, μ=μ_A)
                @test img_A isa A{T, 3}
                @test Array(img_A) ≈ img rtol=rtol
                @test radon!(fill!(similar(sinogram_A), NaN), A(x), angles; geometry, μ=μ_A) ≈ sinogram_A
                @test backproject!(fill!(similar(img_A), NaN), sinogram_A, angles; geometry, μ=μ_A) ≈ img_A
            end
        end
    end
end
