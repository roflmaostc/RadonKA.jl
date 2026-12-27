using LinearAlgebra

@testset "Cone beams and rays in 3D" begin
    @testset "Constructors" begin
        g = RadonFlexibleCone((4, 7, 5), (0, 0), (-3:3, (-2:1)'))
        @test g.center == (3, 4, 3)
        @test all(g.distance .≈ hypot(4, 7) / 2)
        @test g.detector_size == (7, 4)
        @test RadonFlexibleCone((4, 7, 5), (0, 0), (-3:3, 0)).detector_size == (7, 1)
        @test RadonFlexibleCone((4, 7, 5), (0, 0), (0, 0), ones(3, 2), center=(1, 2, 3.5), distance=(5, 2)).detector_size == (3, 2)
        @test_throws DimensionMismatch RadonFlexibleCone((4, 7, 5), (0, 0), (-3:3, -2:1))
        @test_throws DimensionMismatch RadonFlexibleCone((4, 7, 5), (0, 0), (-3:3, 0), ones(6))
        @test_throws ArgumentError RadonFlexibleCone((4, 0, 5), (0, 0), (-3:3, 0))
        @test_throws ArgumentError RadonFlexibleCone((4, 7, 5), (0, 0), (-3:3, 0), distance=(3, -3))
        @test_throws ArgumentError RadonFlexibleCone((4, 7, 5), (0, 0), (ones(2, 2, 2), 0))
        x, angles = ones(4, 7, 5), [0, 0.3]
        @test size(radon(x, angles; geometry=g)) == (7, 2, 4)
        @test size(backproject(ones(7, 2, 4), angles; geometry=g)) == (4, 7, 5)
        @test_throws DimensionMismatch radon(ones(4, 7, 4), angles; geometry=g)
        @test_throws DimensionMismatch radon!(ones(7, 2, 5), x, angles; geometry=g)
        @test_throws DimensionMismatch backproject(ones(7, 3, 4), angles; geometry=g)
        @test_throws DimensionMismatch backproject!(ones(4, 7, 4), ones(7, 2, 4), angles; geometry=g)
        @test_throws DimensionMismatch radon(x, angles; geometry=g, μ=ones(4, 7, 4))
        # the third dimension of the detector would be lost
        @test_throws ArgumentError radon(ones(4, 7), angles; geometry=RadonFlexibleCone((4, 7, 1), (0, 0), (-3:3, (-2:1)')))
        @test isempty(radon(x, Float64[]; geometry=g))
        @test iszero(backproject(ones(7, 0, 4), Float64[]; geometry=g))
    end

    angles = [0, π / 2, π, 3π / 2, 2π, 0.3, π / 4, 2.2, 4.0, 5.1, 1e-3]

    @testset "Compare with a simple implementation, size $sz" for sz in [(1, 1, 1), (4, 4, 4), (9, 14, 11), (13, 5, 40)]
        d = hypot(sz[1], sz[2]) / 2
        n, m = ceil(Int, 2d) ÷ 2 + 2, sz[3] ÷ 2 + 2
        geometries = [
            # cone beams where the point source is at the center or somewhere else
            RadonFlexibleCone(sz, (0, 0), (-n:n, (-m:m)'), distance=(3d, 2d)),
            RadonFlexibleCone(sz, (0.3, 2.2), ((-n:n) .+ 0.5, (-m:m)' .+ 0.5), center=sz ./ 2 .+ 0.2, distance=(3d, 2d)),
            # The order of the rays is reversed
            RadonFlexibleCone(sz, (0, 0), (n:-1:-n, (m:-1:-m)'), rand(2n + 1, 2m + 1), distance=(3d, 2d)),
            # fine sampling, several rays cross the boundaries of a voxel
            RadonFlexibleCone(sz, (0, 0), (-n:0.7:n, (-m:0.3:m)'), distance=(2d, 2d)),
            # parallel rays, also exactly on the grid lines
            RadonFlexibleCone(sz, (-n:n, (-m:m)'), (-n:n, (-m:m)')),
            RadonFlexibleCone(sz, ((-n:n) .+ 0.5, (-m:m)' .+ 0.5), ((-n:n) .+ 0.5, (-m:m)' .+ 0.5)),
            # a single ray along z, or not equally spaced
            RadonFlexibleCone(sz, (0, 1.3), (-n:n, 0), rand(2n + 1)),
            RadonFlexibleCone(sz, (0, 0), (-n:n, [-1.1, 0.1, 0.4]')),
            # The ray crosses the full volume in z direction
            RadonFlexibleCone(sz, (0, 3sz[3]), (-n:n, (-m:m)' .- 3sz[3])),
            # arbitrary rays
            RadonFlexibleCone(sz, (4d .* rand(7, 5) .- 2d, 2m .* rand(7, 5) .- m), (4d .* rand(7, 5) .- 2d, 2m .* rand(7, 5) .- m), rand(7, 5)),
            RadonFlexibleCone(sz, (d .* rand(7, 5), 3m .* rand(7, 5)), (-d .* rand(7), -3m .* rand(7, 5)), distance=(1, 0.5), center=(-1.3, 2, 1.1))]
        methods = Set{Any}()
        for geometry in geometries, μ in [nothing, 0.1, 0.2 .* rand(sz...)]
            x, y = randn(sz), randn(RadonKA._sinogram_size(geometry, length(angles), sz[3]))
            sinogram, img = RadonKA._radon_reference(x, angles, geometry, μ), RadonKA._backproject_reference(y, angles, geometry, μ)
            @test dot(sinogram, y) ≈ dot(x, img) atol=1e-9
            @test radon(x, angles; geometry, μ) ≈ sinogram atol=1e-9
            @test backproject(y, angles; geometry, μ) ≈ img atol=1e-9
            @test radon(Float32.(x), angles; geometry, μ) ≈ sinogram atol=1e-3 * (1 + norm(sinogram))
            @test backproject(Float32.(y), angles; geometry, μ) ≈ img atol=1e-3 * (1 + norm(img))

            # the volume can be processed in several bands
            if !(μ isa AbstractArray)
                res = similar(sinogram)
                RadonKA._radon_cone!(res, x, Float64.(angles), geometry, μ, 3)
                @test res ≈ sinogram atol=1e-9
            end
            res = similar(img)
            RadonKA._backproject_cone_rays!(res, y, Float64.(angles), geometry, μ)
            @test res ≈ img atol=1e-9
            if isnothing(μ)
                z = RadonKA._cone_columns(geometry, Float64)
                push!(methods, isnothing(z) ? nothing : (typeof(z), RadonKA._cone_crossings(geometry, z)))
            end
        end
        # all methods are tested
        @test nothing in methods
        @test any(m -> !isnothing(m) && m[2] == 1, methods) && any(m -> !isnothing(m) && m[2] > 1, methods)
        @test any(m -> !isnothing(m) && m[1] == RadonKA.ConeColumns{Float64, true}, methods)
        @test any(m -> !isnothing(m) && m[1] == RadonKA.ConeColumns{Float64, false}, methods)
    end

    @testset "Same as a rectangle for rays perpendicular to the axis" begin
        sz = (12, 9, 5)
        x, in_height, out_height, weights = rand(sz...), range(-7, 7, 21), range(-3, 4, 21), rand(21)
        rectangle = RadonFlexibleRectangle(sz[1:2], in_height, out_height, weights, distance=(20, 11), center=(5.5, 4))
        z = (1:5)' .- 3
        cone = RadonFlexibleCone(sz, (in_height, z), (out_height, z), weights, distance=(20, 11), center=(5.5, 4, 3))
        for μ in [nothing, 0.1, 0.1 .* x]
            sinogram = radon(x, angles; geometry=rectangle, μ)
            @test radon(x, angles; geometry=cone, μ) ≈ sinogram
            @test backproject(sinogram, angles; geometry=cone, μ) ≈ backproject(sinogram, angles; geometry=rectangle, μ)
        end
        # A point source, and only a single slice
        x = rand(12, 9)
        rectangle = RadonFlexibleRectangle((12, 9), zeros(21), in_height, distance=(20, 11))
        cone = RadonFlexibleCone((12, 9, 1), (0, 0), (in_height, 0), distance=(20, 11))
        @test radon(x, angles; geometry=cone) ≈ radon(x, angles; geometry=rectangle)
        @test backproject(radon(x, angles; geometry=cone), angles; geometry=cone) ≈ 
              backproject(radon(x, angles; geometry=rectangle), angles; geometry=rectangle)
    end

    @testset "Analytical: Gaussian" begin
        # The integral of a Gaussian along a line only depends on the distance of the line to its center
        sz, σ, center = (41, 50, 45), 5.0, (21, 26, 23)
        position = (4.3, -6.1, 5.2)
        x = [exp(-sum(abs2, (i, j, k) .- center .- position) / 2σ^2) for i in 1:sz[1], j in 1:sz[2], k in 1:sz[3]]
        source, detector = 100, 60
        height, z = -30:2:30, (-25:2.5:25)'
        geometry = RadonFlexibleCone(sz, (0, 0), (height, z); distance=(source, detector), center)
        sinogram = radon(x, angles; geometry)
        theory = map(CartesianIndices(sinogram)) do I
            s, c = sincos(angles[I[2]])
            start = [c * source, s * source, 0]
            direction = normalize([-c * detector - s * height[I[1]], -s * detector + c * height[I[1]], z[I[3]]] - start)
            distance = norm(cross(direction, collect(position) - start))
            return sqrt(2π) * σ * exp(-distance^2 / 2σ^2)
        end
        # the voxels are the only approximation
        @test sinogram ≈ theory rtol=0.03
        @test maximum(sinogram) > 11
    end

    @testset "Analytical: box and absorption" begin
        sz = (10, 12, 20)
        # diagonal ray through all corners
        geometry = RadonFlexibleCone(sz, (6, 10), (-6, -10), distance=5, center=sz ./ 2 .+ 0.5)
        ℓ = hypot(sz...)
        @test only(radon(ones(sz), [0]; geometry)) ≈ ℓ
        # rays along z are only possible as limit
        geometry = RadonFlexibleCone(sz, (0.2, 1e6), (0.2, -1e6), distance=1, center=sz ./ 2 .+ 0.5)
        @test only(radon(ones(sz), [0]; geometry)) ≈ 20 rtol=1e-5

        # The ray enters the volume, and is attenuated voxel by voxel
        geometry = RadonFlexibleCone(sz, (0, 0), (0, 5), distance=5, center=sz ./ 2 .+ 0.4)
        x = zeros(sz)
        x[1, 6, :] .= 1
        slope, μ = hypot(10, 5) / 10, 0.07
        @test only(radon(x, [0]; geometry)) ≈ slope
        @test only(radon(x, [0]; geometry, μ)) ≈ slope * exp(-μ * 10 * slope)
        @test only(radon(x, [0]; geometry, μ=fill(μ, sz))) ≈ slope * exp(-μ * 10 * slope)
    end

    @testset "Reconstruction of a cone beam" begin
        # a few steps of gradient descent. It converges only if both operators match
        N = 16
        x = zeros(N, N, N)
        x[5:9, 6:12, 4:12] .= 1
        geometry = RadonFlexibleCone((N, N, N), (0, 0), (-16:16, (-16:16)'), distance=(40, 20))
        θ = range(0, 2π, 41)[1:40]
        sinogram = radon(x, θ; geometry)
        img, direction = zero(x), zero(x)
        residual = backproject(sinogram, θ; geometry)
        direction .= residual
        for _ in 1:30
            Ad = radon(direction, θ; geometry)
            α = sum(abs2, residual) / sum(abs2, Ad)
            img .+= α .* direction
            new = residual .- α .* backproject(Ad, θ; geometry)
            direction .= new .+ sum(abs2, new) / sum(abs2, residual) .* direction
            residual = new
        end
        @test img ≈ x rtol=0.02
    end

    @testset "In-place, other number types and arrays" begin
        geometry = RadonFlexibleCone((6, 7, 5), (0, 0), (-4:4, (-3:3)'), distance=(20, 10))
        x, y = rand(6, 7, 5), rand(9, length(angles), 7)
        @test radon!(fill(NaN, size(y)), x, angles; geometry) == radon(x, angles; geometry)
        @test backproject!(fill(NaN, size(x)), y, angles; geometry) == backproject(y, angles; geometry)
        @test radon(big.(x), angles; geometry) isa Array{BigFloat, 3}
        @test radon(big.(x), angles; geometry) ≈ radon(x, angles; geometry)
        @test backproject(big.(y), angles; geometry, μ=0.1) ≈ backproject(y, angles; geometry, μ=0.1)
        @test radon(round.(Int, 10 .* x), angles; geometry) ≈ radon(round.(10 .* x), angles; geometry)
        c = x .+ im .* reverse(x)
        @test radon(c, angles; geometry) ≈ radon(x, angles; geometry) .+ im .* radon(reverse(x), angles; geometry)
        @test radon(view(x, :, :, :), range(0, 1, 4); geometry) ≈ radon(x, collect(range(0, 1, 4)); geometry)
        @test size(backproject_filtered(y, angles; geometry)) == (6, 7, 5)
    end

    @testset "Gradients" begin
        geometry = RadonFlexibleCone((4, 5, 3), (0, 0), (-3:3, (-1:1)' .+ 0.1), distance=(9, 6))
        x, θ = randn(4, 5, 3), [0.1, 0.7, 2.0]
        for μ in [nothing, 0.1, rand(4, 5, 3)]
            constant = (θ ⊢ ChainRulesTestUtils.NoTangent(), geometry ⊢ ChainRulesTestUtils.NoTangent(), μ ⊢ ChainRulesTestUtils.NoTangent())
            test_rrule(RadonKA._radon, x, constant...)
            test_rrule(RadonKA._backproject, randn(7, 3, 3), constant...)
        end
    end
end
