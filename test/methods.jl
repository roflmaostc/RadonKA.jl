# There are several internal methods which evaluate the same operator. 
# Compare all of them with the straightforward implementation in `reference.jl`.

# The methods write into an existing array. NaN ensures that all previous values are overwritten
function out_of_place(radon_method!::Function)
    return function (img, angles, weights, geometry, μ)
        sinogram = fill!(similar(img, (length(weights), length(angles), size(img, 3))), NaN)
        radon_method!(sinogram, img, angles, weights, geometry, μ)
        return sinogram
    end
end

function out_of_place(backproject_method!::Function, args)
    return function (sinogram, angles, weights, geometry, μ)
        img = fill!(similar(sinogram, (RadonKA._image_size(geometry)..., size(sinogram, 3))), NaN)
        backproject_method!(img, sinogram, angles, weights, geometry, μ, args...)
        return img
    end
end

all_radon_methods() = map(out_of_place, (RadonKA._radon_packed!, RadonKA._radon_direct!))

# all methods which support this geometry
function all_backproject_methods(geometry, μ, ::Type{T}) where T
    methods = Any[(RadonKA._backproject_direct!, ()), 
                  (RadonKA._backproject_lockstep!, ()),
                  (RadonKA._backproject_private!, (1,)),
                  (RadonKA._backproject_private!, (3,))]
    if isnothing(μ) || (μ isa Number && geometry isa RadonKA.RadonCircle)
        spacing = RadonKA._equal_spacing(geometry, T)
        isnothing(spacing) || push!(methods, (RadonKA._backproject_pixels!, spacing))
        order = RadonKA._ray_order(geometry)
        isnothing(order) || push!(methods, (RadonKA._backproject_pixels_flexible!, (order,)))
    end
    return [out_of_place(method!, args) for (method!, args) in methods]
end

@testset "Internal methods" begin
    # Multiples of π/2 are tested separately. In Float64 they are not exactly parallel to an axis and
    # rounding errors of the reference decide whether the last pixel is included.
    angles = [0.3, 0, 1.2, 2.2, π / 4, 4.0, 5.1, 1e-3, 6.2]

    @testset "Same as reference: N=$N, Nz=$Nz" for N in [4, 5, 16, 33], Nz in [1, 3, 7, 18]
        r = (N - 1) ÷ 2
        array = randn((N, N, Nz))
        weights = randn(2r + 1)
        random = sort(r .* (2 .* rand(2r + 1) .- 1))
        geometries = [RadonParallelCircle(N, -r:r),
                      RadonParallelCircle(N, r:-1:-r, weights),
                      # different sampling
                      RadonParallelCircle(N, range(-r + 0.013, r - 0.02, 4r)),
                      RadonParallelCircle(N, collect(range(-r + 0.013, r - 0.02, max(2, r ÷ 2)))),
                      RadonParallelCircle(N, [0.3]),
                      RadonParallelCircle(N, -1:1),
                      # not equidistant
                      RadonParallelCircle(N, random, weights),
                      RadonParallelCircle(N, reverse(random)),
                      RadonFlexibleCircle(N, -r:r, 0.37 .* (-r:r)),
                      RadonFlexibleCircle(N, r:-1:-r, 0.37 .* (r:-1:-r)),
                      # focus at the exit, at the entrance and at the edge of the circle
                      RadonFlexibleCircle(N, -r:r, zeros(2r + 1), weights),
                      RadonFlexibleCircle(N, zeros(2r + 1), -r:r),
                      RadonFlexibleCircle(N, random, fill(r, 2r + 1)),
                      # some rays are identical
                      RadonFlexibleCircle(N, repeat(random, inner=2), repeat(random, inner=2)),
                      # rays cross each other
                      RadonFlexibleCircle(N, -r:r, 0.9 .* (r:-1:-r))]
        for geometry in geometries, μ in [nothing, 0.07, 0.2 .* rand(N, N, Nz)]
            sinogram = RadonKA._radon_reference(array, angles, geometry, μ)
            y = randn(size(sinogram))
            img = RadonKA._backproject_reference(y, angles, geometry, μ)
            w = Float64.(collect(geometry.weights))

            @test radon(array, angles; geometry, μ) ≈ sinogram
            @test backproject(y, angles; geometry, μ) ≈ img
            for method in all_radon_methods()
                @test method(array, angles, w, geometry, μ) ≈ sinogram
            end
            for method in all_backproject_methods(geometry, μ, Float64)
                @test method(y, angles, w, geometry, μ) ≈ img
            end
        end
    end

    @testset "Order of the rays" begin
        @test RadonKA._ray_order(RadonFlexibleCircle(9, -4:4, zeros(9))) === false
        @test RadonKA._ray_order(RadonFlexibleCircle(9, 4:-1:-4, zeros(9))) === true
        @test isnothing(RadonKA._ray_order(RadonFlexibleCircle(9, -4:4, 4:-1:-4)))
        @test RadonKA._ray_order(RadonFlexibleRectangle(9, -4:4, -4:4)) === false
        # the focus is outside of the image, or in the center
        @test RadonKA._ray_order(RadonFlexibleRectangle(9, zeros(9), -4:4, distance=20)) === false
        @test isnothing(RadonKA._ray_order(RadonFlexibleRectangle(9, zeros(9), -4:4, distance=(0, 20))))
    end

    @testset "Float32 is as accurate as the reference" begin
        N = 200
        array = rand(Float32, N, N, 2)
        angles_32 = Float32.(range(0.01, 6, 50))
        geometry = RadonParallelCircle(N, -99:99)
        for μ in [nothing, 0.01f0, 0.01f0 .* array]
            truth = radon(Float64.(array), Float64.(angles_32); μ)
            sinogram = radon(array, angles_32; μ)
            @test eltype(sinogram) == Float32
            @test sum(abs, sinogram .- truth) ≤ 1.1 * sum(abs, RadonKA._radon_reference(array, angles_32, geometry, μ) .- truth)

            y = rand(Float32, size(sinogram))
            truth = backproject(Float64.(y), Float64.(angles_32); μ)
            error_reference = sum(abs, RadonKA._backproject_reference(y, angles_32, geometry, μ) .- truth)
            @test eltype(backproject(y, angles_32; μ)) == Float32
            for method in all_backproject_methods(geometry, μ, Float32)
                @test sum(abs, method(y, angles_32, ones(Float32, 199), geometry, μ) .- truth) ≤ 1.1 * error_reference
            end
        end
    end

    @testset "Multiples of π/2" begin
        for T in [Float32, Float64], N in [5, 33], μ in [nothing, 0.1], h in [-(N - 1)÷2:(N-1)÷2, (-(N - 1)÷2+1:(N-1)÷2-1) .+ 0.3]
            geometry = RadonParallelCircle(N, h)
            array = rand(T, N, N)
            y = rand(T, length(h), 1)
            for (angle, rot) in [(π / 2, rotr90), (π, rot180), (3π / 2, rotl90), (2π, identity)]
                @test radon(array, T[angle]; geometry, μ) ≈ radon(rot(array), T[0]; geometry, μ)
                @test rot(backproject(y, T[angle]; geometry, μ)) ≈ backproject(y, T[0]; geometry, μ)
            end
        end
    end

    @testset "Rays on grid lines belong to the pixel with the higher index" begin
        for T in [Float32, Float64], N in [10, 11], geometry in [RadonParallelCircle(N, [-1.5, -0.5, 0.5, 1.5]), RadonParallelRectangle(N, [-1.5, -0.5, 0.5, 1.5])]
            array = rand(T, N, N, 1)
            angles_T = T[0, π / 2, π, 3π / 2]
            center = N ÷ 2 + 1
            y = rand(T, 4, 4, 1)
            w = ones(T, 4)
            for method in all_radon_methods()
                sinogram = method(array, angles_T, w, geometry, nothing)
                @test all(>(0), sinogram)
                if geometry isa RadonParallelRectangle
                    @test sinogram[:, 1] ≈ [sum(array[:, center + i]) for i in -1:2]
                    @test sinogram[:, 2] ≈ [sum(array[center + i, :]) for i in 2:-1:-1]
                    @test sinogram[:, 3] ≈ [sum(array[:, center + i]) for i in 2:-1:-1]
                end
                for backproject_method in all_backproject_methods(geometry, nothing, T)
                    @test sum(sinogram .* y) ≈ sum(backproject_method(y, angles_T, w, geometry, nothing) .* array)
                end
            end
        end
    end

    @testset "No ray is shifted by a pixel with Float32" begin
        # the ray starts almost at a grid line, so the distance `φ` to it is smaller than the rounding error of the position
        for position in Float32[7, 300, 1000], φ in Float32[1f-3, 1f-6, 1f-9, 0.4]
            @test RadonKA._first_slab(position - φ, 1f0, φ) == position - 1
            @test RadonKA._first_slab(position + φ, -1f0, φ) == position
            @test RadonKA._first_slab(position, 1f0, 1f0) == position
            @test RadonKA._first_slab(position, -1f0, 1f0) == position - 1
        end

        # close to the axes the minor coordinate is sensitive to rounding errors, so skip them
        angles = filter(α -> abs(sin(2α)) > 0.02, 2f0π .* rand(Float32, 300))
        x = rand(Float32, 200, 260, 1)
        geometry = RadonParallelRectangle((200, 260), -165:165)
        w = ones(Float32, 331)
        reference = radon(Float64.(x), Float64.(angles); geometry)
        for method in all_radon_methods()
            @test maximum(abs, method(x, angles, w, geometry, nothing) .- reference) < 0.05
        end
        y = rand(Float32, 331, length(angles), 1)
        reference = backproject(Float64.(y), Float64.(angles); geometry)
        for method in all_backproject_methods(geometry, nothing, Float32)
            @test maximum(abs, method(y, angles, w, geometry, nothing) .- reference) < 0.05
        end
    end

    @testset "Other number types" begin
        array = rand(9, 9)
        geometry = RadonParallelCircle(9, -4:4)
        sinogram = radon(big.(array), angles)
        @test eltype(sinogram) == BigFloat
        @test sinogram ≈ radon(array, angles)
        # the atomic operations don't support BigFloat
        @test backproject(Float16.(sinogram), angles; geometry) ≈ backproject(Float64.(sinogram), angles; geometry) rtol=0.05
        @test radon(Float16.(array), angles) ≈ radon(array, angles) rtol=0.05
        @test_throws ArgumentError radon(big.(array), angles, geometry=RadonParallelRectangle(9))
        @test_throws ArgumentError backproject(big.(array), angles, geometry=RadonParallelRectangle(9, -4:4))
    end

    @testset "Edge cases" begin
        x = randn((8, 8, 4))
        y = randn((7, 3))
        for geometry in [RadonParallelCircle(8, -3:3), RadonParallelRectangle(8, -3:3)]
            @test size(radon(x, Float64[]; geometry)) == (7, 0, 4)
            @test backproject(zeros(7, 0, 4), Float64[]; geometry) == zeros(8, 8, 4)
            @test_throws DimensionMismatch radon(x, [0, 1]; geometry, μ=ones(8, 8))
            @test_throws DimensionMismatch backproject(randn((7, 2, 4)), [0, 1]; geometry, μ=ones(8, 8))
            @test_throws AssertionError backproject(y, [0, 1]; geometry)
            @test radon(view(x, :, :, 2:3), [0, 0.3]; geometry) ≈ radon(x[:, :, 2:3], [0, 0.3]; geometry)
        end
        # not quadratic
        @test_throws AssertionError radon(ones(8, 9), [0, 1])
    end

    @testset "Gradients" begin
        no_tangent(x) = x ⊢ ChainRulesTestUtils.NoTangent()
        for N in [5, 10], Nz in [1, 2]
            x = randn((N, N, Nz))
            r = (N - 1) ÷ 2
            for geometry in [RadonParallelCircle(N, -r:r), RadonFlexibleCircle(N, -r:r, 0 .* (-r:r), -r:r), 
                             RadonParallelRectangle(N, -r:r), RadonFlexibleRectangle(N, -r:r, 2 .* (-r:r))],
                μ in [nothing, 0.1, rand(N, N, Nz)]
                args = no_tangent.(([0, π / 4, 2π, 0.1, 2.0], geometry, μ))
                test_rrule(RadonKA._radon, x, args...)
                test_rrule(RadonKA._backproject, randn((2r + 1, 5, Nz)), args...)
            end
        end
    end
end
