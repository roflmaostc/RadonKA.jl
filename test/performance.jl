# The optimized methods have to be faster than the straightforward implementation.
# In practice, the factor is much larger than required here, so the tests are robust on a busy machine. 
# See `benchmark/benchmark.jl` for real benchmarks.

@testset "Performance" begin
    N, Nz = 200, 16
    r = (N - 1) ÷ 2
    x = rand(Float32, N, N, Nz)
    angles = Float32.(range(0, 2π, 60))
    minimum_time(f) = (f(); minimum(@elapsed(f()) for _ in 1:3))

    for (geometry, name) in [(RadonParallelCircle(N, -r:r), "parallel"), (RadonFlexibleCircle(N, -r:r, 0.5 .* (-r:r)), "flexible")],
        (μ, name_μ, factor) in [(nothing, "nothing", 2), (0.01f0, "constant", 2), (0.01f0 .* x, "array", 1)]

        y = radon(x, angles; geometry, μ)
        t = minimum_time(() -> radon(x, angles; geometry, μ))
        t_reference = minimum_time(() -> RadonKA._radon_reference(x, angles, geometry, μ))
        t_back = minimum_time(() -> backproject(y, angles; geometry, μ))
        t_back_reference = minimum_time(() -> RadonKA._backproject_reference(y, angles, geometry, μ))
        @info "$name, μ $name_μ: speed-up of radon $(round(t_reference / t, digits=1)), backproject $(round(t_back_reference / t_back, digits=1))"
        @test factor * t < t_reference
        @test factor * t_back < t_back_reference
    end

    # The rectangle is as fast as the circle. The rays are about 4 / π longer
    t_circle = minimum_time(() -> radon(x, angles; geometry=RadonParallelCircle(N, -r:r)))
    t_rectangle = minimum_time(() -> radon(x, angles; geometry=RadonParallelRectangle(N, -r:r)))
    @test t_rectangle < 4 * t_circle

    # the type of the result is known by the compiler
    y = radon(x, angles)
    @test @inferred(radon(x, angles)) isa Array{Float32, 3}
    @test @inferred(backproject(y, angles)) isa Array{Float32, 3}

    # The memory consumption is dominated by the result and a few copies of the image
    radon(x, angles)
    @test @allocated(radon(x, angles)) < sizeof(y) + 4 * sizeof(x)
end
