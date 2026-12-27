# There are several internal methods which evaluate the same operator. 
# Compare all of them with the straightforward implementation in `reference.jl`.

# The methods write into an existing array. NaN ensures that all previous values are overwritten
function out_of_place(radon_method!::Function, args...)
    return function (img, angles, weights, geometry, μ)
        sinogram = fill!(similar(img, (length(weights), length(angles), size(img, 3))), NaN)
        radon_method!(sinogram, img, angles, weights, geometry, μ, args...)
        return sinogram
    end
end

function out_of_place_adjoint(backproject_method!::Function, args...)
    return function (sinogram, angles, weights, geometry, μ)
        img = fill!(similar(sinogram, (RadonKA._image_size(geometry)..., size(sinogram, 3))), NaN)
        backproject_method!(img, sinogram, angles, weights, geometry, μ, args...)
        return img
    end
end

# the last ones process the image in several small bands
all_radon_methods() = [out_of_place(RadonKA._radon_packed!), 
                       out_of_place(RadonKA._radon_direct!), 
                       out_of_place(RadonKA._radon_packed!, Val(4), 5), 
                       out_of_place(RadonKA._radon_packed!, Val(1), 2)]

# all methods which support this geometry
function all_backproject_methods(geometry, μ, ::Type{T}) where T
    methods = Any[(RadonKA._backproject_direct!, ()), 
                  (RadonKA._backproject_lockstep!, ()),
                  (RadonKA._backproject_lockstep!, (3,)),
                  (RadonKA._backproject_private!, (1,)),
                  (RadonKA._backproject_private!, (3,))]
    if !(μ isa AbstractArray)
        push!(methods, (RadonKA._backproject_bands!, ()))
        push!(methods, (RadonKA._backproject_bands!, (Val(1),)))
        spacing = RadonKA._equal_spacing(geometry, T)
        isnothing(spacing) || push!(methods, (RadonKA._backproject_pixels!, spacing))
        push!(methods, (RadonKA._backproject_pixels_flexible!, ()))
    end
    return [out_of_place_adjoint(method!, args...) for (method!, args) in methods]
end

# exit height of a ray which is refracted at a cylinder with radius r and refractive index n
function refracted(h, r, n)
    α, β = asin(h / r), asin(h / r / n)
    return r * sin(α - 2 * (α - β))
end

@testset "Internal methods" begin
    # Multiples of π/2 are tested separately. In Float64 they are not exactly parallel to an axis and
    # rounding errors of the reference decide whether the last pixel is included.
    angles = [0.3, 0, 1.2, 2.2, π / 4, 4.0, 5.1, 1e-3, 6.2]

    # 1, 4, 8 or 16 slices are processed at once
    @testset "Same as reference: N=$N, Nz=$Nz" for (N, Nz) in [(4, 1), (5, 3), (33, 7), (16, 18)]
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
                      RadonFlexibleCircle(N, -r:r, 0.91 .* (r:-1:-r)),
                      # the refraction at a vial, the outer rays cross each other
                      RadonFlexibleCircle(N, -r:r, refracted.(-r:r, r, 1.5)),
                      RadonFlexibleCircle(N, r:-1:-r, refracted.(r:-1:-r, r, 1.5), weights),
                      # completely random
                      RadonFlexibleCircle(N, r .* (2 .* rand(3r) .- 1), r .* (2 .* rand(3r) .- 1))]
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

    @testset "Several bands" begin
        for N in [128, (70, 201), (150, 63)], μ in [nothing, 0.01], crossing in [false, true]
            h = range(-31, 30, 151)
            out_height = crossing ? -0.7 .* h : h
            geometry = N isa Int ? RadonFlexibleCircle(N, h, out_height) : RadonFlexibleRectangle(N, h, out_height)
            array, y = randn(RadonKA._image_size(geometry)..., 21), randn(151, length(angles), 21)
            methods = all_backproject_methods(geometry, μ, Float64)
            img = first(methods)(y, angles, ones(151), geometry, μ)
            for method in methods[2:end]
                @test method(y, angles, ones(151), geometry, μ) ≈ img
            end
            for method in all_radon_methods()
                @test sum(method(array, angles, ones(151), geometry, μ) .* y) ≈ sum(array .* img)
            end
        end
    end

    @testset "Exponential function" begin
        for T in [Float32, Float64], K in [1, 4, 8, 16], f in [RadonKA._exp, RadonKA._exp_tuple]
            x = T.(range(-86, 87, 16 * 1000))
            y = reinterpret(T, f.(reinterpret(NTuple{K, T}, x)))
            @test all(@. abs(y - exp(big(x))) < eps(y))
            @test f(ntuple(k -> k == 1 ? T(-Inf) : T(0), Val(K))) == ntuple(k -> k == 1 ? T(0) : T(1), Val(K))
            @test all(iszero, f(ntuple(_ -> T(-1000), Val(K))))
        end
    end

    @testset "Opaque pixels" begin
        # no light behind the pixels with an infinite absorption
        μ = zeros(16, 16, 9)
        μ[8, 4:12, :] .= Inf
        for μ in [μ, Float32.(μ)]
            img = backproject(ones(eltype(μ), 15, 1, 9), [0]; μ)
            @test all(isfinite, img)
            @test all(iszero, img[1:8, 6:11, :]) || all(iszero, img[8:end, 6:11, :])
            @test all(img[9:12, 6:11, :] .≈ 1) || all(img[4:7, 6:11, :] .≈ 1)
        end
    end

    @testset "Lookup table for the rays" begin
        # number of groups of contiguous rays which are at the same position. `nothing` if there are too many
        function n_layers(in_height, out_height, N=101, r=50.0)
            par = RadonKA.FlexibleParameters((51.0, 51.0), r, nothing, r, 1e-12, Int32(length(in_height)), Int32(16 * 7), nothing)
            lines = RadonKA._similar_packed(in_height, RadonKA.Packed{4, Float64}, (length(in_height) + 1,))
            RadonKA.flexible_rays_kernel!(RadonKA.KernelAbstractions.CPU())(lines, RadonKA._align(similar(lines)), in_height, out_height, RadonKA.CircleRegion(r), length(in_height), 
                                                 ndrange=length(lines))
            lookup = RadonKA._flexible_lookup(lines, par)
            return isnothing(lookup) ? nothing : length(lookup) ÷ (16 * 7)^2
        end
        h = collect(-50.0:50)
        @test n_layers(h, h) == 1
        # the rays only cross outside of the circle
        @test n_layers(reverse(h), 0.3 .* reverse(h)) ≤ 2
        @test n_layers(h, zeros(101)) ≤ 2
        @test 1 < n_layers(h, refracted.(h, 50, 1.5)) ≤ 3
        @test isnothing(n_layers(50 .* sin.(1:700), 50 .* cos.(1:700)))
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

    @testset "Type stability" begin
        geometries = [RadonParallelCircle(8, -3:3), RadonFlexibleCircle(8, -3:3, zeros(7)), RadonParallelRectangle((8, 8)), 
                      RadonFlexibleRectangle((8, 8), -3:3, zeros(7)), RadonFlexibleCone((8, 8, 2), (0, 0), (-3:3, (0:1)'))]
        for T in [Float32, Float64], geometry in geometries, μ in [nothing, T(0.1), rand(T, 8, 8, 2)]
            x = rand(T, 8, 8, 2)
            sinogram = @inferred radon(x, angles; geometry, μ)
            @test sinogram isa Array{T, 3}
            @test (@inferred backproject(sinogram, angles; geometry, μ)) isa Array{T, 3}
        end
        @test (@inferred radon(rand(Float32, 8, 8), angles)) isa Matrix{Float32}
        @test (@inferred backproject_filtered(rand(Float32, 7, length(angles)), angles)) isa Matrix{Float32}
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
        for (N, Nz) in [(5, 2), (6, 1)]
            x = randn((N, N, Nz))
            r = (N - 1) ÷ 2
            # the circles are tested in `runtests.jl`
            for geometry in [RadonParallelRectangle(N, -r:r), RadonFlexibleRectangle(N, -r:r, 2 .* (-r:r))],
                μ in [nothing, 0.1, rand(N, N, Nz)]
                args = no_tangent.(([0, π / 4, 2π, 0.1, 2.0], geometry, μ))
                test_rrule(RadonKA._radon, x, args...)
                test_rrule(RadonKA._backproject, randn((2r + 1, 5, Nz)), args...)
            end
        end
    end
end
