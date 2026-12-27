include("oracle.jl")

@testset "Rectangular geometries" begin
    @testset "Constructors" begin
        g = RadonParallelRectangle((4, 7))
        @test g.center == (3, 4)
        # covers the full diagonal
        @test g.in_height == -5:5
        @test g.weights == ones(11)
        @test RadonParallelRectangle(5, -2:2).size == (5, 5)
        @test RadonParallelRectangle((5, 5), -2:2, 1:5, center=(1.5, 2)).center == (1.5, 2)
        @test RadonFlexibleRectangle((4, 7), 1:3, 1:3, distance=5).distance == (5, 5)
        @test RadonFlexibleRectangle((3, 4), 1:3, 1:3).distance == (2.5, 2.5)
        @test RadonFlexibleRectangle(4, 1:3, 1:3, 1:3, distance=(3, 5)).weights == 1:3
        @test_throws DimensionMismatch RadonParallelRectangle((4, 7), 1:3, 1:4)
        @test_throws DimensionMismatch RadonFlexibleRectangle((4, 7), 1:3, 1:4)
        @test_throws ArgumentError RadonParallelRectangle((0, 7), 1:3)
        @test_throws ArgumentError RadonFlexibleRectangle((4, 7), 1:3, 1:3, distance=(-3, 2))
        @test_throws DimensionMismatch radon(ones(4, 6), [0], geometry=g)
    end

    # Compare with an independent brute force implementation
    @testset "Oracle: size $sz, Nz=$Nz, center $center" for (sz, Nz) in [((1, 1), 1), ((1, 5), 5), ((4, 4), 1), ((5, 8), 5), ((12, 3), 1), ((17, 14), 5)], 
                                                            center in [sz .÷ 2 .+ 1, sz .÷ 2 .+ (0.3, 1.21), (-3.4, 2.0)]
        angles = [0, π / 2, π, 3π / 2, 2π, 0.3, π / 4, 1.2, 2.2, 4.0, 5.1, 1e-3, 6.2]
        d = hypot(sz...) / 2
        geometries = [RadonParallelRectangle(sz; center),
                      # rays on the grid lines, a fine sampling and random rays
                      RadonParallelRectangle(sz, -3.5:3.5; center),
                      RadonParallelRectangle(sz, (-d:0.4:d) .+ 0.013; center),
                      RadonParallelRectangle(sz, sort(3d .* (rand(11) .- 0.5)), rand(11); center),
                      # point source
                      RadonFlexibleRectangle(sz, zeros(15), range(-3d, 3d, 15), rand(15); center, distance=(4d + 5, 3d)),
                      # points within the image
                      RadonFlexibleRectangle(sz, range(-d, d, 9), 0.2 .* range(-d, d, 9); center, distance=(1.0, 0.5)),
                      # random rays which cross each other
                      RadonFlexibleRectangle(sz, 4d .* (rand(9) .- 0.5), 4d .* (rand(9) .- 0.5); center)]
        for geometry in geometries, μ in [nothing, 0.07, 0.3 .* rand(sz..., Nz)]
            n = length(geometry.in_height)
            x, y = randn(sz..., Nz), randn(n, length(angles), Nz)
            sinogram, img = similar(y), similar(x)
            A = μ isa AbstractArray ? nothing : oracle_matrix(geometry, angles, μ)
            for z in 1:Nz
                Az = μ isa AbstractArray ? oracle_matrix(geometry, angles, μ[:, :, z]) : A
                sinogram[:, :, z] .= reshape(Az * vec(x[:, :, z]), n, :)
                img[:, :, z] .= reshape(Az' * vec(y[:, :, z]), sz)
            end
            @test radon(x, angles; geometry, μ) ≈ sinogram atol=1e-9
            @test backproject(y, angles; geometry, μ) ≈ img atol=1e-9
            w = Float64.(collect(geometry.weights))
            for method in all_radon_methods()
                @test method(x, angles, w, geometry, μ) ≈ sinogram atol=1e-9
            end
            for method in all_backproject_methods(geometry, μ, Float64)
                @test method(y, angles, w, geometry, μ) ≈ img atol=1e-9
            end
        end
    end

    angles = [0.1, 0.8, 1.9, 3.3, 4.6, 5.9]

    @testset "Same as the circle for objects within the circle" begin
        for N in [20, 21], μ in [nothing, 0.05]
            r = (N - 1) ÷ 2
            # rows and columns, relative to the center of rotation
            u = (1:N) .- (N ÷ 2 + 1)
            x = randn(N, N, 2) .* (u .^ 2 .+ u'.^2 .< (r - 2)^2)
            isnothing(μ) && @test radon(x, angles, geometry=RadonParallelRectangle(N, -r:r)) ≈ radon(x, angles)

            # the same rays, given at another distance
            hin, hout = -r:r, 0.3 .* (-r:r)
            uin, uout = sqrt.(r^2 .- hin.^2) .+ 0.5, -sqrt.(r^2 .- hout.^2)
            slope = (hin .- hout) ./ (uin .- uout)
            offset = hin .- slope .* uin
            geometry = RadonFlexibleRectangle(N, offset .+ 50 .* slope, offset .- 30 .* slope, distance=(50, 30))
            isnothing(μ) && @test radon(x, angles; geometry) ≈ radon(x, angles, geometry=RadonFlexibleCircle(N, hin, hout))
        end
    end

    @testset "Rotation by 90 degrees" begin
        # the center of the rotated image is the center only for an odd size
        for sz in [(7, 13), (21, 9)], μ in [nothing, 0.1]
            x = randn(sz)
            sinogram = radon(x, angles .+ π / 2; geometry=RadonParallelRectangle(sz, -12:12), μ)
            @test sinogram ≈ radon(rotr90(x), angles; geometry=RadonParallelRectangle(reverse(sz), -12:12), μ)
        end
    end

    @testset "Padding with zeros and center of rotation" begin
        x = randn(6, 9)
        padded = zeros(15, 20)
        padded[4:9, 8:16] .= x
        for center in [(4, 5), (2.3, 7.9)]
            sinogram = radon(x, angles, geometry=RadonParallelRectangle((6, 9), -12:0.7:12; center))
            @test sinogram ≈ radon(padded, angles, geometry=RadonParallelRectangle((15, 20), -12:0.7:12, center=center .+ (3, 7)))
        end
    end

    @testset "Parallel limit of the fan beam" begin
        x = rand(10, 14)
        parallel = RadonParallelRectangle((10, 14), (-8:8) .+ 0.1)
        flexible = RadonFlexibleRectangle((10, 14), (-8:8) .+ 0.1, (-8:8) .+ 0.1)
        @test radon(x, angles, geometry=parallel) ≈ radon(x, angles, geometry=flexible)
        # source at a very large distance
        far = RadonFlexibleRectangle((10, 14), zeros(17), (-8:8) .+ 0.1, distance=(1e9, 0))
        @test radon(x, angles, geometry=parallel) ≈ radon(x, angles, geometry=far) rtol=1e-6
        # The precision of Float32 is sufficient for a source with a realistic distance
        fan = RadonFlexibleRectangle((10, 14), zeros(17), 2 .* (-8:8), distance=(1f5, 1f5))
        @test radon(Float32.(x), angles, geometry=fan) ≈ radon(x, angles, geometry=fan) rtol=1e-4
    end

    @testset "Linearity, slices, weights and adjoint" begin
        for T in [Float32, Float64], sz in [(12, 30), (31, 16)]
            weights = rand(25)
            for (geometry, unweighted) in [(RadonParallelRectangle(sz, -12:12, weights), RadonParallelRectangle(sz, -12:12)),
                                           (RadonFlexibleRectangle(sz, zeros(25), -24:2:24, weights, distance=50), 
                                            RadonFlexibleRectangle(sz, zeros(25), -24:2:24, distance=50))],
                μ in [nothing, T(0.05), T(0.1) .* rand(T, sz..., 6)]
                x₁, x₂ = randn(T, sz..., 6), randn(T, sz..., 6)
                sinogram = radon(x₁, angles; geometry, μ)
                @test eltype(sinogram) == T
                @test radon(2 .* x₁ .- 3 .* x₂, angles; geometry, μ) ≈ 2 .* sinogram .- 3 .* radon(x₂, angles; geometry, μ)
                @test sinogram ≈ weights .* radon(x₁, angles; geometry=unweighted, μ)
                μ₃ = μ isa AbstractArray ? μ[:, :, 3] : μ
                @test sinogram[:, :, 3] ≈ radon(x₁[:, :, 3], angles; geometry, μ=μ₃)

                y = randn(T, size(sinogram))
                img = backproject(y, angles; geometry, μ)
                @test eltype(img) == T
                @test size(img) == size(x₁)
                @test sum(Float64.(sinogram) .* y) ≈ sum(Float64.(img) .* x₁) atol=1e-5 * sqrt(sum(abs2, sinogram) * sum(abs2, y))
                @test img[:, :, 3] ≈ backproject(y[:, :, 3], angles; geometry, μ=μ₃)
            end
        end
    end

    @testset "Constant absorption is the same as an array" begin
        # The absorption outside of the image is 0 in both cases
        for sz in [(12, 30), (31, 16)], geometry in [RadonParallelRectangle(sz), RadonFlexibleRectangle(sz, zeros(25), -24:2:24, distance=50)]
            x = rand(sz...)
            sinogram = radon(x, angles; geometry, μ=0.1)
            @test sinogram ≈ radon(x, angles; geometry, μ=fill(0.1, sz))
            @test backproject(sinogram, angles; geometry, μ=0.1) ≈ backproject(sinogram, angles; geometry, μ=fill(0.1, sz))
        end
    end

    @testset "Complex, integers and gradients of the API" begin
        geometry = RadonParallelRectangle((6, 9))
        z = randn(ComplexF64, 6, 9)
        @test radon(z, angles; geometry) ≈ radon(real(z), angles; geometry) .+ 1im .* radon(imag(z), angles; geometry)
        @test radon(ones(Int, 6, 9), angles; geometry) ≈ radon(ones(6, 9), angles; geometry)
        x = randn(6, 9)
        @test Zygote.gradient(x -> sum(abs2, radon(x, angles; geometry)), x)[1] ≈ 2 .* backproject(radon(x, angles; geometry), angles; geometry)
    end
end
