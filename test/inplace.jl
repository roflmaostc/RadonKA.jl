@testset "In-place versions" begin
    angles = [0.1, 0.8, 2.3, 4.0]
    geometries = (RadonParallelCircle(20, -9:9), RadonFlexibleCircle(20, -9:9, zeros(19)), RadonParallelRectangle((20, 13)), 
                  RadonFlexibleRectangle((13, 20), zeros(7), -9:3:9, distance=20))
    @testset "$(typeof(geometry)), nz=$nz, $T" for (geometry, nz, T) in zip(
            geometries, ((), (6,), (1,), (6,)), (Float64, Float32, ComplexF64, Int))
        x = rand(T === Int ? (0:9) : T, RadonKA._image_size(geometry)..., nz...)
        for μ in (nothing, 0.1, 0.1 .* rand(size(x)...))
            sinogram = radon(x, angles; geometry, μ)
            # previous values are overwritten
            y = fill!(similar(sinogram), NaN)
            @test radon!(y, x, angles; geometry, μ) === y
            @test y ≈ sinogram

            img = backproject(sinogram, angles; geometry, μ)
            z = fill!(similar(img), NaN)
            @test backproject!(z, sinogram, angles; geometry, μ) === z
            @test z ≈ img
        end
    end

    @testset "Default geometry, N=$N" for N in (9, 10)
        x = rand(N, N)
        sinogram = radon(x, angles)
        @test radon!(zero(sinogram), x, angles) ≈ sinogram
        geometry = RadonParallelCircle(N, -(N - 1)÷2:(N - 1)÷2)
        @test backproject!(zero(x), sinogram, angles) ≈ backproject(sinogram, angles; geometry)
    end

    @testset "Views and other number types" begin
        x = rand(10, 10, 6)
        sinogram = radon(x, angles)
        y, z = zero(sinogram), zero(x)
        for slices in (1:4, 5:6)
            radon!(view(y, :, :, slices), view(x, :, :, slices), angles)
            backproject!(view(z, :, :, slices), view(sinogram, :, :, slices), angles)
        end
        radon!(view(y, :, :, 3), view(x, :, :, 3), angles)
        @test y ≈ sinogram
        @test z ≈ backproject(sinogram, angles)
        # not contiguous
        backproject!(view(z, :, :, 1:2:5), view(sinogram, :, :, 1:2:5), angles)
        @test z ≈ backproject(sinogram, angles)
        @test radon!(zeros(Float32, size(sinogram)), x, angles) ≈ sinogram
        @test backproject!(zeros(Float32, size(x)), sinogram, angles) ≈ z
        x_big = big.(x[:, :, 1])
        @test radon!(zeros(BigFloat, 9, 4), x_big, angles) ≈ sinogram[:, :, 1]
    end

    @testset "Large views with $N pixels" for N in (120, 300), Nz in (1, 5)
        x = rand(Float32, N, N, Nz)
        angles = range(0f0, 2f0π, 90)
        padded = zeros(Float32, N, N, Nz + 2)
        sinogram = radon(x, angles)
        backproject!(view(padded, :, :, 2:Nz+1), sinogram, angles)
        @test padded[:, :, 2:end-1] ≈ backproject(sinogram, angles)
        @test iszero(padded[:, :, [1, Nz + 2]])
    end

    @testset "Wrong sizes" begin
        x, sinogram = zeros(10, 10, 2), zeros(9, 4, 2)
        for sz in ((8, 4, 2), (10, 4, 2), (9, 3, 2), (9, 4, 1), (9, 4, 3))
            @test_throws DimensionMismatch radon!(zeros(sz), x, angles)
        end
        for sz in ((10, 10, 1), (10, 10, 3), (10, 11, 2), (8, 8, 2))
            @test_throws Union{DimensionMismatch, AssertionError} backproject!(zeros(sz), sinogram, angles)
            @test_throws DimensionMismatch backproject!(zeros(sz), sinogram, angles; geometry=RadonParallelCircle(10, -4:4))
        end
    end

    @testset "No copy of the result" begin
        x = rand(Float32, 128, 128, 32)
        angles = range(0f0, 2f0π, 300)
        sinogram = radon(x, angles)
        radon!(sinogram, x, angles)
        @test @allocated(radon!(sinogram, x, angles)) < sizeof(sinogram) ÷ 2
    end
end
