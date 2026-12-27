# The packages for automatic differentiation usually don't work with prereleases of Julia
if isempty(VERSION.prerelease)

using LinearAlgebra
using DifferentiationInterface: AutoEnzyme, AutoForwardDiff, AutoMooncake, AutoMooncakeForward, AutoReverseDiff, AutoZygote, 
                                Constant, SecondOrder
import DifferentiationInterface as DI
import Enzyme, ForwardDiff, Mooncake, ReverseDiff

const REVERSE_BACKENDS = [AutoZygote(), AutoMooncake(), AutoReverseDiff(), 
                          AutoEnzyme(mode=Enzyme.Reverse, function_annotation=Enzyme.Const)]
const FORWARD_BACKENDS = [AutoForwardDiff(), AutoMooncakeForward(), 
                          AutoEnzyme(mode=Enzyme.Forward, function_annotation=Enzyme.Const)]

@testset "Automatic differentiation" begin
    angles = [0.1, 0.7, 1.9, 3.0]
    N = 8
    loss(op, x, y, angles, geometry, μ) = sum(abs2, op(x, angles; geometry, μ) .- y)

    @testset "$backend" for backend in [REVERSE_BACKENDS; FORWARD_BACKENDS]
        # The rules don't depend on the geometry, so not all combinations are tested. The compilation takes a long time
        circle, flexible = RadonParallelCircle(N, -3:3), RadonFlexibleCircle(N, -3:3, 0.5 .* (-3:3))
        rectangle = RadonParallelRectangle((N, N + 3))
        @testset "Gradient $(typeof(geometry)), nz=$nz, μ $(typeof(μ))" for (geometry, nz, μ) in [
                (circle, (), nothing), (circle, (2,), 0.05), (flexible, (2,), nothing), (flexible, (), 0.05 .* rand(N, N)),
                (rectangle, (), 0.05), (rectangle, (2,), 0.05 .* rand(N, N + 3, 2))]
            x = rand(RadonKA._image_size(geometry)..., nz...)
            y = rand(length(geometry.in_height), length(angles), nz...)

            grad = DI.gradient(x -> loss(radon, x, y, angles, geometry, μ), backend, x)
            @test grad ≈ 2 .* backproject(radon(x, angles; geometry, μ) .- y, angles; geometry, μ)

            grad = DI.gradient(y -> loss(backproject, y, x, angles, geometry, μ), backend, y)
            @test grad ≈ 2 .* radon(backproject(y, angles; geometry, μ) .- x, angles; geometry, μ)
        end

        x, dx = rand(N, N), rand(N, N)
        y = radon(x, angles)
        @testset "Operators" begin
            f(x) = radon(x, angles)
            @test only(DI.pushforward(f, backend, x, (dx,))) ≈ radon(dx, angles)
            @test only(DI.pullback(f, backend, x, (y,))) ≈ backproject(y, angles)
            batch = DI.pushforward(f, backend, x, (dx, x))
            @test batch[1] ≈ radon(dx, angles) && batch[2] ≈ y
        end

        @testset "Cone beam, μ $μ" for μ in [nothing, 0.05]
            geometry = RadonFlexibleCone((4, 5, 3), (0, 0), (-3:3, (-1:2)'), distance=(9, 6))
            volume, sinogram = rand(4, 5, 3), rand(7, length(angles), 4)
            grad = DI.gradient(x -> loss(radon, x, sinogram, angles, geometry, μ), backend, volume)
            @test grad ≈ 2 .* backproject(radon(volume, angles; geometry, μ) .- sinogram, angles; geometry, μ)
            grad = DI.gradient(y -> loss(backproject, y, volume, angles, geometry, μ), backend, sinogram)
            @test grad ≈ 2 .* radon(backproject(sinogram, angles; geometry, μ) .- volume, angles; geometry, μ)
        end

        # ReverseDiff doesn't support mutation, Zygote neither
        backend isa Union{AutoZygote, AutoReverseDiff} || @testset "In-place" begin
            radon_angles!(y, x) = (radon!(y, x, angles); nothing)
            backproject_angles!(x, y) = (backproject!(x, y, angles); nothing)
            @test only(DI.pushforward(radon_angles!, zero(y), backend, x, (dx,))) ≈ radon(dx, angles)
            @test only(DI.pullback(radon_angles!, zero(y), backend, x, (y,))) ≈ backproject(y, angles)
            @test only(DI.pushforward(backproject_angles!, zero(x), backend, y, (2y,))) ≈ 2 .* backproject(y, angles)
            @test only(DI.pullback(backproject_angles!, zero(x), backend, y, (dx,))) ≈ radon(dx, angles)
        end

        @testset "Constant arguments" begin
            l(x, y, angles) = sum(abs2, radon(x, angles) .- y)
            @test DI.gradient(l, backend, dx, Constant(y), Constant(angles)) ≈ 2 .* backproject(radon(dx .- x, angles), angles)
        end

        @testset "Filtered backprojection" begin
            fbp(y) = sum(abs2, backproject_filtered(y, angles))
            @test dot(DI.gradient(fbp, backend, y), y) ≈ 2 * fbp(y)
            # gradient with respect to the filter
            filter = rand(size(y, 1))
            g(filter) = sum(abs2, backproject_filtered(y, angles; filter))
            numerical = [(g(filter .+ 1e-4 .* (1:7 .== i)) - g(filter .- 1e-4 .* (1:7 .== i))) / 2e-4 for i in 1:7]
            @test DI.gradient(g, backend, filter) ≈ numerical rtol=1e-6
        end

        @testset "No silent errors for μ" begin
            l(μ) = sum(abs2, radon(x, angles; μ))
            @test try !isfinite(DI.derivative(l, backend, 0.1)) catch e; !(e isa UndefVarError) end
            @test try !any(isfinite, DI.gradient(l, backend, fill(0.1, N, N))) catch e; !(e isa UndefVarError) end
        end
    end

    @testset "Complex numbers $backend" for backend in REVERSE_BACKENDS[[1, 2, 4]]
        x = rand(ComplexF64, N, N)
        @test DI.gradient(x -> sum(abs2, radon(x, angles)), backend, x) ≈ 2 .* backproject(radon(x, angles), angles)
    end

    @testset "Hessian vector product" begin
        x, dx = rand(N, N), rand(N, N)
        l(x) = sum(abs2, radon(x, angles) .^ 2)
        hvp_exact = 12 .* backproject(radon(x, angles) .^ 2 .* radon(dx, angles), angles)
        for inner in (AutoZygote(), AutoReverseDiff())
            @test only(DI.hvp(l, SecondOrder(AutoForwardDiff(), inner), x, (dx,))) ≈ hvp_exact
        end
    end
end

end
