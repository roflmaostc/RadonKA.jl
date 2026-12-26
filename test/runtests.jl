using RadonKA
using Test
using FiniteDifferences
using ChainRulesTestUtils
using Zygote

@testset "RadonKA.jl" begin
    @testset "Simple radon test" begin
        x = zeros((6,6)); x[4,3] = 1
        @test radon(x, [0, π / 2, π, (3 / 2) * π, 2π]) ≈ [0.0 0.0 0.0 0.0 0.0; 1.0 0.0 0.0 0.0 1.0; 0.0 1.0 0.0 1.0 0.0; 0.0 0.0 1.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0] 
        x = zeros((6,6)); x[4,4] = 1
        @test radon(x, [0, π / 2, π, (3 / 2) * π, 2π]) ≈ [0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0; 1.0 1.0 1.0 1.0 1.0; 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0]
        x = zeros((6,6)); x[3,3] = 1
        @test radon(x, [0, π / 2, π, (3 / 2) * π, 2π]) ≈ [0.0 0.0 0.0 0.0 0.0; 1.0 0.0 0.0 1.0 1.0; 0.0 0.0 0.0 0.0 0.0; 0.0 1.0 1.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0]

        x = zeros((7,7)); x[4,4] = 1
        @test radon(x, [0, π / 2, π, (3 / 2) * π, 2π]) ≈ [0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0; 1.0 1.0 1.0 1.0 1.0; 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0]
        x = zeros((7,7)); x[4,3] = 1
        @test radon(x, [0, π / 2, π, (3 / 2) * π, 2π]) ≈ [0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0; 1.0 0.0 0.0 0.0 1.0; 0.0 1.0 0.0 1.0 0.0; 0.0 0.0 1.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0] 

        x = zeros((5,5));x[3,3] = 1
        @test radon(x, [0], geometry = RadonParallelCircle(5, (-1:0.25:1) .- 0.1)) ≈ [0.0; 0.0; 0.0; 1.0; 1.0; 1.0; 1.0; 0.0; 0.0;;]
        @test radon(x, [0], geometry = RadonParallelCircle(5, (-1:0.25:1) .+ 0.1)) ≈ [0.0; 0.0; 1.0; 1.0; 1.0; 1.0; 0.0; 0.0; 0.0;;]
        @test radon(x, [0], geometry = RadonParallelCircle(5, [0.499])) == [1.0;;]
        @test radon(x, [0], geometry = RadonParallelCircle(5, [-0.499])) == [1.0;;]
        @test radon(x, [0], geometry = RadonParallelCircle(5, [-0.5001])) == [0.0;;]
        @test radon(x, [0], geometry = RadonParallelCircle(5, [+0.5001])) == [0.0;;]
    end

    @testset "radon accepts array wrappers" begin
        x = randn((8, 8, 4))
        angles = [0, 0.3, π / 2]
        @test radon(view(x, :, :, 2:3), angles) ≈ radon(x[:, :, 2:3], angles)
        @test radon(view(x, :, :, 2), angles) ≈ radon(x[:, :, 2], angles)
        @test radon(PermutedDimsArray(x, (2, 1, 3)), angles) ≈ radon(permutedims(x, (2, 1, 3)), angles)

        # 2D `backproject` returns a view, chaining both operations has to work
        sinogram = randn((7, 3))
        @test radon(backproject(sinogram, angles), angles) ≈ radon(collect(backproject(sinogram, angles)), angles)
        @test Zygote.gradient(s -> sum(abs2, radon(backproject(s, angles), angles)), sinogram)[1] isa AbstractMatrix{Float64}
    end

    @testset "Simple backproject test" begin
        sinogram = zeros(Float32, (9, 2, 1))
	    sinogram[5, :, 1] .= 1
        @test backproject(sinogram, [0.0f0, π * 0.5]) ≈ Float32[0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0; 0.0 1.0 1.0 1.0 1.0 2.0 1.0 1.0 1.0 1.0; 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0;;;] 


        @test backproject(sinogram[:, 1, :], Float32[π / 4 + π]) == Float32[0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.96446574 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 1.4142138 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 1.4142135 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 1.4142132 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 1.4142137 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.4142133 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.3486991f-6 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0] 
    end
    
    @testset "Simple API test" begin
        array = ones((6,6))
        @test radon(array, [0]) ≈ [1.0; 3.7320508075688767; 5.0; 3.7320508075688767; 1.0;;]
        @test radon(array, [0], geometry = RadonParallelCircle(6, -2:2:2)) ≈ [1.0; 5.0; 1.0;;]
        @test radon(array, [π], geometry = RadonParallelCircle(6, -2:2:2)) ≈ [1.0; 5.0; 1.0;;]
        @test radon(array, [0], geometry=RadonParallelCircle(6, -2:2, [12, 10, 8, 7, -3])) ≈ radon(array, [0], geometry=RadonParallelCircle(6, -2:2)) .* [12, 10, 8, 7, -3]
        @test radon(array, [0], geometry=RadonFlexibleCircle(6, -2:2, -2:2)) ≈ radon(array, [0], geometry=RadonParallelCircle(6, -2:2))
        @test radon(array, [-π/8], geometry=RadonParallelCircle(6, -2:2)) ≈ radon(array, [π/8], geometry=RadonParallelCircle(6, -2:2))[end:-1:begin, :]
        @test radon(array, [π/8], geometry=RadonFlexibleCircle(6, -2:2, [0,0,0,0,0])) ≈ radon(array, [-π/8], geometry=RadonFlexibleCircle(6, -2:2, [0,0,0,0,0]))[end:-1:begin, :]
    
        @test radon(array, [0], geometry = RadonFlexibleCircle(6, -2:2, [0, 0, 0, 0, 0], [2, 1, 0, 1, 2])) ≈ [5.122499389946278; 3.8348232886767164; 0.0; 3.834823288676716; 5.122499389946278;;]


        sinogram = ones((3, 1))
        @test backproject(sinogram, [0], geometry = RadonFlexibleCircle(20, [0, 0, 0], [0, 0, 0])) ≈ [0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]

        @test backproject(sinogram, [0], geometry = RadonFlexibleCircle(20, [-5, 0, 5], [0, 0, 0])) ≈ [0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 3.0848743343786964 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.8356890637711426 1.4134962068364105 0.8356890637711426 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0424371671893484 1.0 1.0424371671893484 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0424371671893484 1.0 1.0424371671893484 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.42219285693473696 0.620244310254611 1.0 0.620244310254611 0.42219285693473696 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.042437167189348 0.0 1.0 0.0 1.042437167189348 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0424371671893484 0.0 1.0 0.0 1.0424371671893484 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.008696650098325685 1.0337405170910223 0.0 1.0 0.0 1.0337405170910223 0.008696650098325685 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0424371671893484 0.0 0.0 1.0 0.0 0.0 1.0424371671893484 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.042437167189348 0.0 0.0 1.0 0.0 0.0 1.042437167189348 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0424371671893484 0.0 0.0 1.0 0.0 0.0 1.0424371671893484 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.6376376104512703 0.40479955673807827 0.0 0.0 1.0 0.0 0.0 0.40479955673807827 0.6376376104512703 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 1.0424371671893482 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0424371671893484 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 1.0424371671893482 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0424371671893484 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.22414140361486262 0.8182957635744856 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.8182957635744816 0.22414140361486629 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 1.0424371671893482 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 1.042437167189348 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.5038252833980154 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.5038252833980154 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]

        @test ≈(sum(backproject(sinogram, [0], geometry=RadonFlexibleCircle(20, 0.01 .+[-1,0,1], 0.01 .+[-1,0,1]))) + 1, sum(backproject(sinogram, [0], geometry=RadonFlexibleCircle(20, 0.00 .+[-1,0,1], 0.00 .+[-1,0,1]))), rtol=0.001)
    end

    @testset "Rays on grid lines are not lost" begin
        for T in [Float32, Float64], N in [10, 11, 101]
            geometry = RadonParallelCircle(N, [-1.5, -0.5, 0.5, 1.5])
            angles = T[0, π / 2, π, 3π / 2, 2π]
            sinogram = radon(ones(T, N, N), angles; geometry)
            @test all(≈(sinogram[:, 1:1]), eachcol(sinogram) .|> c -> reshape(c, :, 1))
            @test all(>(N - 3), sinogram)
            # each ray deposits its full length
            @test sum(backproject(ones(T, 4, 5), angles; geometry)) ≈ sum(sinogram)
        end
    end

    @testset "Exponential backproject" begin
	    sinogram = zeros(Float64, (9, 1))
	    sinogram[5, :] .= 1


        angles = [0]
        arr = backproject(sinogram, angles, μ=0.1)
        @test exp.(-(9:-1:1) .* 0.1) ≈ arr[begin+1:end, 6][:]
        
        angles = [π]
        arr = backproject(sinogram, angles, μ=0.1)
        @test exp.(-(1:1:8).* 0.1) ≈ arr[begin+1:end-1, 6][:]
    end

    @testset "Rays almost parallel to an axis are not truncated" begin
        for T in [Float32, Float64], N in [17, 33, 257]
            r = (N - 1) ÷ 2
            # Skip rays which leave the circle (almost) exactly at the corner of a pixel, they are sensitive to rounding errors
            heights = filter(h -> abs(rem(sqrt((r + 0.5)^2 - h^2) - 0.5, 1, RoundNearest)) > 0.01, (-r+1:r-1) .+ 0.3)
            geometry = RadonParallelCircle(N, heights)
            # N is odd, so the array is symmetric 
            reference = radon(ones(T, N, N), T[0]; geometry)
            y = ones(T, length(heights), 1)
            reference_sum = sum(backproject(y, T[0]; geometry))
            for angle in [0, π / 2, π, 3π / 2, 2π], δ in [0, 1e-7, -1e-7, 1e-6, -1e-6]
                @test radon(ones(T, N, N), T[angle + δ]; geometry) ≈ reference rtol=1e-3
                @test sum(backproject(y, T[angle + δ]; geometry)) ≈ reference_sum rtol=1e-4
            end
        end
    end

    @testset "Compare with array absorption" begin
	    sinogram = zeros(Float64, (9, 10))
	    sinogram[5, :] .= 1
        angles = range(0, 2π, 10)
        arr1 = backproject(sinogram, angles, μ=0.1)
        arr2 = backproject(sinogram, angles, μ=0.1 * ones((10, 10)))
        @test all(.≈(arr1, arr2, rtol=0.001))

        
        array = zeros((16, 16,1))
        arr1 = radon(array, angles, μ=0.1)
        arr2 = radon(array, angles, μ=0.1 * ones((16, 16)))
        @test all(.≈(arr1, arr2, rtol=0.001))

    end


    @testset "Wrong size of absorption array" begin
        array = ones((16, 16, 3))
        sinogram = ones((15, 2, 3))
        angles = [0, 0.3]
        for sz in [(16, 16), (8, 8), (16, 16, 1), (15, 15, 3), (16, 16, 4)]
            @test_throws DimensionMismatch radon(array, angles, μ=ones(sz))
            @test_throws DimensionMismatch backproject(sinogram, angles, μ=ones(sz))
        end
        @test size(radon(array, angles, μ=ones((16, 16, 3)))) == (15, 2, 3)
        @test size(backproject(sinogram, angles, μ=ones((16, 16, 3)))) == (16, 16, 3)
        @test size(radon(array[:, :, 1], angles, μ=ones((16, 16)))) == (15, 2)
        @test size(backproject(sinogram[:, :, 1], angles, μ=ones((16, 16)))) == (16, 16)
    end

    @testset "Compare with theoretical radon" begin

        array = zeros((16, 16,1))
	    array[12,9] = 1
   
        angles = range(0, 2pi, 100)
        sg = radon(array, angles)
        sg2 = radon(array[:, :, 1], angles)
        @test sg[:,:, 1] ≈ sg2
    	theory = zeros(size(sg))

    	i = 1
    	for θ in angles
    		cc = size(sg, 1) ÷ 2 + 1
    		x,y = (11, 8) .- (cc)
    	
    		y,x = [cos(θ) sin(θ); -sin(θ) cos(θ)] * [x, y]
    
    		c =  cc + x + 1f-8
    
    		c1 = floor(Int, c)
    		c2 = ceil(Int, c)
    
    		theory[c1, i] += (c2 - c)
    		theory[c2, i] += (c - c1)
    		i += 1
    	end
    
        @test ≈(sg, theory, rtol=0.3)


    end


    @testset "Complex and integer arrays" begin
        angles = [0, 0.3, π / 2]
        for sz in [(8, 8), (8, 8, 3)], μ in [nothing, 0.1, fill(0.1, sz)]
            x = randn(ComplexF64, sz)
            sinogram = radon(x, angles; μ)
            @test real(sinogram) ≈ radon(real(x), angles; μ)
            @test imag(sinogram) ≈ radon(imag(x), angles; μ)
            y = randn(ComplexF64, size(sinogram))
            img = backproject(y, angles; μ)
            @test real(img) ≈ backproject(real(y), angles; μ)
            @test imag(img) ≈ backproject(imag(y), angles; μ)
            # adjoint
            @test sum(conj.(y) .* sinogram) ≈ sum(conj.(img) .* x)

            fbp = backproject_filtered(y, angles; μ)
            @test real(fbp) ≈ backproject_filtered(real(y), angles; μ)
            @test imag(fbp) ≈ backproject_filtered(imag(y), angles; μ)
        end
        x = randn(ComplexF64, (8, 8))
        @test eltype(radon(ComplexF32.(x), angles)) == ComplexF32
        @test Zygote.gradient(x -> sum(abs2, radon(x, angles)), x)[1] ≈ 2 .* backproject(radon(x, angles), angles)

        for x in [rand(1:10, (8, 8)), rand(Bool, (8, 8)), rand(8, 8) .> 0.5]
            @test radon(x, angles) ≈ radon(Float64.(x), angles)
            @test backproject(x[1:7, 1:3], angles) ≈ backproject(Float64.(x[1:7, 1:3]), angles)
            @test backproject_filtered(x[1:7, 1:3], angles) ≈ backproject_filtered(Float64.(x[1:7, 1:3]), angles)
        end
    end

    @testset "Filtered Backprojection" begin
    	array3 = zeros((32, 32));
	    
	    array3[10:15, 10:11] .= 1
	
	    array3[10:12, 20:26] .= 1
        angles2 = range(0, π, 200);

        sinogram2 = radon(array3, angles2)
        array_filtered = backproject_filtered(sinogram2, angles2)
        @test ≈(array_filtered / sum(array_filtered) .+ 0.1, array3 / sum(array3) .+ 0.1, rtol=0.06)

        geometry = RadonParallelCircle(32, -15:0.1:15)
        sinogram2 = radon(array3, angles2; geometry)
        array_filtered = backproject_filtered(sinogram2, angles2; geometry)
        @test ≈(array_filtered[5:28, 5:28] / sum(array_filtered[5:28, 5:28]) .+ 0.1, array3[5:28, 5:28] / sum(array3[5:28, 5:28]) .+ 0.1, rtol=0.05)

        geometry = RadonParallelCircle(32, -15:0.1:15)
        sinogram2 = radon(array3, angles2; geometry)
        @test ≈(backproject_filtered(sinogram2, angles2; geometry, filter=ones((size(sinogram2, 1)))), backproject(sinogram2, angles2; geometry)) 
        # filter as range
        filter = range(0, 1, size(sinogram2, 1))
        @test backproject_filtered(sinogram2, angles2; geometry, filter) ≈ backproject_filtered(sinogram2, angles2; geometry, filter=collect(filter))
    end

    @testset "Test gradients" begin
        x1 = randn((10, 10, 1))
        x2 = randn((5,5,1)) 
        for x in [x1, x2]
            geometry = RadonParallelCircle(size(x, 1), -(size(x,1)-1)÷2:(size(x,1)-1)÷2) 
            geometry1 = RadonFlexibleCircle(size(x, 1), -(size(x,1)-1)÷2:(size(x,1)-1)÷2, 0 .* (-(size(x,1)-1)÷2:(size(x,1)-1)÷2), (-(size(x,1)-1)÷2:(size(x,1)-1)÷2)) 
            for geometry in [geometry, geometry1]
                test_rrule(RadonKA._radon, x, [0, π/4, π/2, 2π, 0.1, 0.00001] ⊢ ChainRulesTestUtils.NoTangent(), geometry ⊢ ChainRulesTestUtils.NoTangent(), nothing ⊢ ChainRulesTestUtils.NoTangent())
                test_rrule(RadonKA._radon, x, [0, π/4, π/2, 2π, 0.1, 0.00001] ⊢ ChainRulesTestUtils.NoTangent(), geometry ⊢ ChainRulesTestUtils.NoTangent(), randn(size(x)...) ⊢ ChainRulesTestUtils.NoTangent())

                y = radon(x, [0, π/4, π/2, 2π, 0.1, 0.00001])
                test_rrule(RadonKA._backproject, y, [0, π/4, π/2, 2π, 0.1, 0.00001] ⊢ ChainRulesTestUtils.NoTangent(), geometry ⊢ ChainRulesTestUtils.NoTangent(), nothing ⊢ ChainRulesTestUtils.NoTangent())
            
                test_rrule(RadonKA._radon, x, [0, π/4, π/2, 2π, 0.1, 0.00001] ⊢ ChainRulesTestUtils.NoTangent(), geometry ⊢ ChainRulesTestUtils.NoTangent(), 0.1⊢ ChainRulesTestUtils.NoTangent())
                y = radon(x, [0, π/4, π/2, 2π, 0.1, 0.00001])
                test_rrule(RadonKA._backproject, y, [0, π/4, π/2, 2π, 0.1, 0.00001] ⊢ ChainRulesTestUtils.NoTangent(), geometry ⊢ ChainRulesTestUtils.NoTangent(), randn(size(x)...) ⊢ ChainRulesTestUtils.NoTangent())
                test_rrule(RadonKA._backproject, y, [0, π/4, π/2, 2π, 0.1, 0.00001] ⊢ ChainRulesTestUtils.NoTangent(), geometry ⊢ ChainRulesTestUtils.NoTangent(), 0.1 ⊢ ChainRulesTestUtils.NoTangent())
            end
        end
    end

    @testset "Fast mode" begin
        # Multiples of π/2 are tested separately. In Float64 they are not exactly parallel to an axis and
        # rounding errors of the reference decide whether the last pixel is included.
        angles = [0.3, 0, 1.2, 2.2, π / 4, 4.0, 5.1, 1e-3, 6.2]

        @testset "Same as reference: N=$N, Nz=$Nz" for N in [4, 5, 16, 33], Nz in [1, 3, 5]
            r = (N - 1) ÷ 2
            array = randn((N, N, Nz))
            weights = randn(2r + 1)
            geometries = [RadonParallelCircle(N, -r:r),
                          RadonParallelCircle(N, -r:r, weights),
                          RadonParallelCircle(N, r:-1:-r, weights),
                          # different sampling
                          RadonParallelCircle(N, range(-r + 0.013, r - 0.02, 4r)),
                          RadonParallelCircle(N, range(-r + 0.013, r - 0.02, max(2, r ÷ 2))),
                          RadonParallelCircle(N, collect(range(-r + 0.013, r - 0.02, 3r))),
                          RadonParallelCircle(N, [0.3]),
                          RadonParallelCircle(N, -1:1),
                          # not equidistant
                          RadonParallelCircle(N, r .* sin.(range(-1.5, 1.4, 2r + 1)), weights),
                          RadonFlexibleCircle(N, -r:r, 0.37 .* (-r:r)),
                          RadonFlexibleCircle(N, -r:r, zeros(2r + 1), weights),
                          RadonFlexibleCircle(N, -r:r, 0.9 .* (r:-1:-r))]
            for geometry in geometries, μ in [nothing, 0.07, 0.2 .* rand(N, N, Nz)]
                sinogram = radon(array, angles; geometry, μ)
                @test radon(array, angles; geometry, μ, fast=true) ≈ sinogram
                y = randn(size(sinogram))
                @test backproject(y, angles; geometry, μ, fast=true) ≈ backproject(y, angles; geometry, μ)
            end
        end

        # depending on the size, `backproject` chooses one of two methods for those rays. Test both explicitly
        @testset "Backprojection of sorted rays: N=$N, Nz=$Nz" for N in [4, 5, 16, 33], Nz in [1, 3, 7, 18]
            r = (N - 1) ÷ 2
            n = 2r + 1
            random = sort(r .* (2 .* rand(n) .- 1))
            heights = [(-r:r, 0.37 .* (-r:r)),
                       (r:-1:-r, 0.37 .* (r:-1:-r)),
                       (-r:r, zeros(n)),
                       (zeros(n), -r:r),
                       # focus at the edge of the circle
                       (random, fill(r, n)),
                       (random, sort(r .* (2 .* rand(n) .- 1))),
                       # some rays are identical
                       (repeat(random, inner=2), repeat(random, inner=2)),
                       ([0.3], [-0.9])]
            for (in_height, out_height) in heights, μ in [nothing, 0.07]
                geometry = RadonFlexibleCircle(N, in_height, out_height, rand(length(in_height)))
                order = RadonKA._ray_order(geometry)
                @test order === (first(in_height) > last(in_height))
                y = randn(length(in_height), length(angles), Nz)
                reference = backproject(y, angles; geometry, μ)
                @test RadonKA._backproject_pixels_flexible(y, angles, geometry.weights, geometry, μ, order) ≈ reference
                @test RadonKA._backproject_rays(y, angles, geometry.weights, geometry, μ) ≈ reference
            end
            # rays cross each other
            @test isnothing(RadonKA._ray_order(RadonFlexibleCircle(N, -r:r, r:-1:-r)))
        end

        @testset "Float32 is as accurate as reference" begin
            N = 200
            array = rand(Float32, N, N, 2)
            angles_32 = Float32.(range(0.01, 6, 50))
            for μ in [nothing, 0.01f0]
                truth = radon(Float64.(array), Float64.(angles_32); μ)
                sinogram = radon(array, angles_32; μ, fast=true)
                @test eltype(sinogram) == Float32
                @test sum(abs, sinogram .- truth) ≤ 1.1 * sum(abs, radon(array, angles_32; μ) .- truth)

                y = rand(Float32, size(sinogram))
                truth = backproject(Float64.(y), Float64.(angles_32); μ)
                img = backproject(y, angles_32; μ, fast=true)
                @test eltype(img) == Float32
                @test sum(abs, img .- truth) ≤ 1.1 * sum(abs, backproject(y, angles_32; μ) .- truth)
            end
        end

        @testset "Multiples of π/2" begin
            for T in [Float32, Float64], N in [5, 33], μ in [nothing, 0.1], h in [-(N - 1)÷2:(N-1)÷2, (-(N - 1)÷2+1:(N-1)÷2-1) .+ 0.3]
                geometry = RadonParallelCircle(N, h)
                array = rand(T, N, N)
                y = rand(T, length(h), 1)
                for (angle, rot) in [(π / 2, rotr90), (π, rot180), (3π / 2, rotl90), (2π, identity)]
                    @test radon(array, T[angle]; geometry, μ, fast=true) ≈ radon(rot(array), T[0]; geometry, μ)
                    @test rot(backproject(y, T[angle]; geometry, μ, fast=true)) ≈ backproject(y, T[0]; geometry, μ)
                end
            end
        end

        @testset "Rays on grid lines" begin
            for T in [Float32, Float64], N in [10, 11]
                geometry = RadonParallelCircle(N, [-1.5, -0.5, 0.5, 1.5])
                array = rand(T, N, N)
                sinogram = radon(array, T[0, π / 2, π, 3π / 2]; geometry, fast=true)
                @test sinogram[:, 1] ≈ radon(array, T[0]; geometry)[:, 1]
                @test all(>(0), sinogram)
                y = rand(T, 4, 4)
                img = backproject(y, T[0, π / 2, π, 3π / 2]; geometry, fast=true)
                @test sum(sinogram .* y) ≈ sum(img .* array)
            end
        end

        @testset "API" begin
            x = randn((8, 8, 4))
            angles = [0, 0.3, 1.2]
            y = randn((7, 3))
            @test radon(x[:, :, 1], angles, fast=true) ≈ radon(x[:, :, 1], angles)
            @test backproject(y, angles, fast=true) ≈ backproject(y, angles)
            @test backproject_filtered(y, angles, fast=true) ≈ backproject_filtered(y, angles)
            @test backproject_filtered(y, angles, filter=ones(7), fast=true) ≈ backproject_filtered(y, angles, filter=ones(7))
            @test radon(x[:, :, 1], angles, μ=0.1 .* ones(8, 8), fast=true) ≈ radon(x[:, :, 1], angles, μ=0.1 .* ones(8, 8))

            # views, integers and complex numbers
            @test radon(view(x, :, :, 2:3), angles, fast=true) ≈ radon(x[:, :, 2:3], angles)
            @test radon(backproject(y, angles, fast=true), angles, fast=true) ≈ radon(collect(backproject(y, angles)), angles)
            @test radon(ones(Int, 8, 8), angles, fast=true) ≈ radon(ones(8, 8), angles)
            z = randn(ComplexF64, (8, 8))
            @test radon(z, angles, fast=true) ≈ radon(real(z), angles) .+ 1im .* radon(imag(z), angles)

            @test size(radon(x, Float64[], fast=true)) == (7, 0, 4)
            @test backproject(zeros(7, 0, 4), Float64[], fast=true) == zeros(8, 8, 4)
            @test_throws DimensionMismatch radon(x, angles, μ=ones(8, 8), fast=true)
            @test_throws DimensionMismatch backproject(randn((7, 3, 4)), angles, μ=ones(8, 8), fast=true)
            @test_throws AssertionError backproject(y, [0, 1], fast=true)
        end

        @testset "Gradients" begin
            no_tangent(x) = x ⊢ ChainRulesTestUtils.NoTangent()
            for N in [5, 10], Nz in [1, 2]
                x = randn((N, N, Nz))
                r = (N - 1) ÷ 2
                for geometry in [RadonParallelCircle(N, -r:r), RadonFlexibleCircle(N, -r:r, 0 .* (-r:r), -r:r)],
                    μ in [nothing, 0.1, rand(N, N, Nz)]
                    args = no_tangent.(([0, π / 4, 2π, 0.1, 2.0], geometry, μ))
                    test_rrule(RadonKA._radon_fast, x, args...)
                    test_rrule(RadonKA._backproject_fast, randn((2r + 1, 5, Nz)), args...)
                end
            end
            x = randn((10, 10))
            loss(x; fast) = sum(abs2, radon(x, [0, 0.3, 2.0]; fast))
            @test Zygote.gradient(x -> loss(x, fast=true), x)[1] ≈ Zygote.gradient(x -> loss(x, fast=false), x)[1]
        end
    end
end
