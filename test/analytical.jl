# Cases where the result is known analytically. They don't use any other implementation.

@testset "Analytical solutions" begin
    angles = [0, 0.2, π / 4, 1.1, π / 2, 2.5, 3.9, 5.8]

    # position of the pixels relative to the center of rotation
    positions(sz) = [i - sz[1] ÷ 2 - 1 for i in 1:sz[1], j in 1:sz[2]], [j - sz[2] ÷ 2 - 1 for i in 1:sz[1], j in 1:sz[2]]

    # length of a ray with the distance `h` to the center of the rectangle a x b
    function chord(a, b, h, α)
        # height of the trapezoid and its two widths
        s, c = abs(sin(α)), abs(cos(α))
        s < 1e-12 && return abs(h) < b / 2 ? a : 0.0
        c < 1e-12 && return abs(h) < a / 2 ? b : 0.0
        return min(a / c, b / s) * clamp(((a * s + b * c) / 2 - abs(h)) / min(a * s, b * c), 0, 1)
    end

    @testset "Rectangle, exact" begin
        for sz in [(15, 15), (7, 31), (41, 3)], h in [-25:25, range(-20.03, 20.4, 77)]
            geometry = RadonParallelRectangle(sz, h)
            theory = [chord(sz..., h, α) for h in h, α in angles]
            @test radon(ones(sz), angles; geometry) ≈ theory
            # each ray deposits its length
            @test sum(backproject(ones(size(theory)), angles; geometry)) ≈ sum(theory)

            # a smaller rectangle in the center of the image
            x = zeros(sz .+ 10)
            x[6:end-5, 6:end-5] .= 2
            @test radon(x, angles; geometry=RadonParallelRectangle(sz .+ 10, h)) ≈ 2 .* theory
        end
    end

    @testset "Rectangle with a fan beam, exact" begin
        sz = (15, 23)
        source, detector = 40, 60
        heights = -45.3:3:45
        geometry = RadonFlexibleRectangle(sz, zeros(length(heights)), heights, distance=(source, detector))
        # angle of the ray with respect to the central one, and its distance to the center
        γ = atan.(heights ./ (source + detector))
        theory = [chord(sz..., source * sin(γ), α - γ) for γ in γ, α in angles]
        @test radon(ones(sz), angles; geometry) ≈ theory
    end

    @testset "Exponential absorption, exact" begin
        μ = 0.13
        # The absorption is evaluated where the ray leaves the pixel, therefore it is a geometric series 
        series(n) = exp(-μ) * (1 - exp(-μ * n)) / (1 - exp(-μ))
        for N in [9, 21]
            @test all(≈(series(N)), radon(ones(N, N, 1), [0, π / 2, π, 3π / 2]; μ, geometry=RadonParallelRectangle(N, -3:3)))
            @test all(≈(series(N)), radon(ones(N, N, 1), [0, π / 2, π, 3π / 2]; μ, geometry=RadonParallelCircle(N, [0])))
        end
        geometry = RadonParallelRectangle((8, 20), -2:2)
        @test radon(ones(8, 20), [0, π / 2]; μ, geometry) ≈ ones(5) .* [series(8) series(20)]
        # exact integral (1 - exp(-μ * L)) / μ for small pixels
        μ = 1e-3
        geometry = RadonParallelRectangle((100, 200), -20:20)
        theory = [(1 - exp(-μ * chord(100, 200, 0, α))) / μ for α in angles]
        # The central ray. The centers of image and rotation differ by half a pixel for even sizes
        @test radon(ones(101, 201), angles; μ, geometry=RadonParallelRectangle((101, 201), [0]))[1, :] ≈ 
              [(1 - exp(-μ * chord(101, 201, 0, α))) / μ for α in angles] rtol=1e-3

        # The backprojection of a single ray decreases exponentially
        img = backproject([1.0;;], [0]; μ=0.2, geometry=RadonParallelRectangle((12, 5), [0]))
        @test img[:, 3] ≈ exp.(-0.2 .* (12:-1:1))
        @test sum(img) ≈ sum(img[:, 3])
    end

    @testset "Gaussian" begin
        sz = (90, 130)
        X, Y = positions(sz)
        σ₁, σ₂, x₀, y₀ = 5.0, 9.0, 3.3, -8.1
        x = exp.(-(X .- x₀).^2 ./ (2σ₁^2) .- (Y .- y₀).^2 ./ (2σ₂^2))
        # The projection is also a Gaussian
        function theory(h, α, x, y)
            σ = hypot(σ₁ * sin(α), σ₂ * cos(α))
            h₀ = -sin(α) * x + cos(α) * y
            return sqrt(2π) * σ₁ * σ₂ / σ * exp(-(h - h₀)^2 / (2σ^2))
        end
        for T in [Float32, Float64]
            geometry = RadonParallelRectangle(sz)
            @test radon(T.(x), T.(angles); geometry) ≈ theory.(geometry.in_height, angles', x₀, y₀) rtol=5e-3
        end

        # Rays which are parallel to an axis see the pixels as steps, so between the centers of the pixels
        # the discrete image is only a first order approximation
        tilted = filter(α -> abs(sin(2α)) > 1e-3, angles)
        parallel = setdiff(angles, tilted)

        # fan beam
        heights = -80:80
        geometry = RadonFlexibleRectangle(sz, zeros(161), heights, distance=(150, 130))
        γ = atan.(heights ./ 280)
        @test radon(x, tilted; geometry) ≈ theory.(150 .* sin.(γ), tilted' .- γ, x₀, y₀) rtol=5e-3
        @test radon(x, parallel; geometry) ≈ theory.(150 .* sin.(γ), parallel' .- γ, x₀, y₀) rtol=5e-2

        # circle
        X, Y = positions((100, 100))
        x = exp.(-(X .- x₀).^2 ./ (2σ₁^2) .- (Y .- y₀).^2 ./ (2σ₂^2))
        @test radon(x, angles) ≈ theory.(-49:49, angles', x₀, y₀) rtol=5e-3
        # center of rotation next to the center of the image
        geometry = RadonParallelRectangle(100, -49:49, center=(51 + x₀, 51 + y₀))
        @test radon(x, tilted; geometry) ≈ theory.(-49:49, tilted', 0, 0) rtol=5e-3
        @test radon(x, parallel; geometry) ≈ theory.(-49:49, parallel', 0, 0) rtol=5e-2
    end

    @testset "Disk, converges with the resolution" begin
        errors = map([25, 50, 100, 200]) do N
            X, Y = positions((N, N))
            R = 0.35 * N
            # fraction of each pixel which is covered by the disk
            sub = range(-0.5, 0.5, 9)[1:end-1] .+ 1 / 16
            disk = [sum(hypot(x + dx, y + dy) < R for dx in sub, dy in sub) / 64 for (x, y) in zip(X, Y)]
            r = (N - 1) ÷ 2
            theory = [2 * sqrt(max(0, R^2 - h^2)) for h in -r:r, α in angles]
            sum(abs, radon(disk, angles) .- theory) / sum(theory)
        end
        @test issorted(errors, rev=true)
        @test errors[end] < 2e-3
        @test errors[end] < errors[1] / 5
    end

    @testset "Total mass and center of mass" begin
        sz = (17, 12)
        x = rand(sz...)
        X, Y = positions(sz)
        Δ = 0.02
        geometry = RadonParallelRectangle(sz, -15:Δ:15)
        sinogram = radon(x, angles; geometry)
        for (i, α) in enumerate(angles)
            @test sum(sinogram[:, i]) * Δ ≈ sum(x) rtol=2e-3
            # follows a sine
            @test sum(sinogram[:, i] .* geometry.in_height) * Δ ≈ sum(x .* (cos(α) .* Y .- sin(α) .* X)) atol=0.02 * sum(x)
        end
    end

    @testset "Backprojection of a constant sinogram" begin
        # The density of the rays is 1, therefore each pixel receives 1 per angle on average
        many_angles = range(0, 2π, 1001)[1:end-1]
        for (geometry, inner) in [(RadonParallelRectangle((20, 34)), trues(20, 34)),
                                  (RadonParallelCircle(31, -15:15), hypot.(positions((31, 31))...) .< 13)]
            img = backproject(ones(length(geometry.in_height), 1000), many_angles; geometry) ./ 1000
            # One ray always hits the center of the central pixel, the result is the mean chord of a unit square
            center = size(img) .÷ 2 .+ 1
            @test img[center...] ≈ 4 / π * log(1 + √2) rtol=1e-3
            inner[center...] = false
            @test all(≈(1, rtol=0.05), img[inner])
            @test sum(img[inner]) / sum(inner) ≈ 1 rtol=5e-3
        end
        # point response is 1 / distance: each ray through the center deposits its length
        img = backproject(ones(1, 1000), many_angles; geometry=RadonParallelRectangle(101, [0])) ./ 1000
        @test img[51 + 30, 51] ≈ 1 / (π * 30) rtol=0.1
        @test sum(img[hypot.(positions((101, 101))...) .< 40]) ≈ 80 rtol=0.01
    end

    # Rays with arbitrary start and end points
    @testset "Custom rays" begin
        N, r = 129, 64
        positions_1D = -r:r
        # The rays start at the edge of the outermost pixels
        R = r + 0.5
        # A ray enters at the height `h`, is refracted at the surface of a cylinder, and leaves it at `refracted(h, n)`
        deflection(h, n) = asin(h / R) - asin(h / R / n)
        refracted(h, n) = h - 2R * cos(asin(h / R / n)) * sin(deflection(h, n))
        # start and direction of a ray in the coordinate system of the image
        function start_direction(hin, hout, α)
            u, v = [cos(α), sin(α)], [-sin(α), cos(α)]
            start = (sqrt(r^2 - hin^2) + 0.5) * u + hin * v
            path = -sqrt(r^2 - hout^2) * u + hout * v - start
            return start, path, hypot(path...)
        end
        angles = [0.0, 0.4, 1.3, 2.9, 4.4]
        h = -60.0:4:60
        random = [(60 * sin(3i), 60 * cos(5i)) for i in 1:40]
        rays = [("refraction", collect(h), refracted.(h, 1.5)), ("crossing", collect(h), -0.5 .* h), 
                ("random", first.(random), last.(random))]
        μ = 2 / N

        @testset "Line integrals: $name" for (name, hin, hout) in rays
            object(x, y) = exp(-((x - 13)^2 + (y + 8)^2) / 250) + 0.5 * exp(-((x + 20)^2 + (y - 15)^2) / 150)
            absorption(x, y) = μ * (1 + 0.5 * sin(x / 20) * cos(y / 25))
            geometry = RadonFlexibleCircle(N, hin, hout)
            function integral(hin, hout, α, μ_exact)
                start, path, len = start_direction(hin, hout, α)
                n = 2000
                value = optical_length = 0.0
                for t in ((1:n) .- 0.5) ./ n
                    x, y = start + t * path
                    optical_length += μ_exact(x, y) * len / n
                    value += object(x, y) * exp(-optical_length) * len / n
                end
                return value
            end
            img = object.(positions_1D, positions_1D')
            for (μ_exact, μ_radon) in [(Returns(0.0), nothing), (Returns(μ), μ), (absorption, absorption.(positions_1D, positions_1D'))]
                exact = [integral(a, b, α, μ_exact) for (a, b) in zip(hin, hout), α in angles]
                sinogram = radon(img, angles; geometry, μ=μ_radon)
                # The intensity is evaluated at the end of a pixel, hence the value is slightly too small
                @test sinogram ≈ exact rtol=(isnothing(μ_radon) ? 4e-3 : 1e-2)
            end
        end

        # Tomographic printing: Absorbed light in a vial. In contrast to the line integrals, the density of the rays matters.
        @testset "Dose in a vial with n=$n, μ=$μ" for n in (1.0, 1.5), μ in (0.0, 2 / N)
            pattern(h, α) = (1 + 0.6 * cos(h / 7 + 3α)) * exp(-(h / 45)^4)
            angles = range(0, 2π, 101)[1:end-1]
            # the ray `h` which passes the point `(u, v)` in the coordinate system of the detector
            distance(h, u, v) = (δ = deflection(h, n); (v - h) * cos(δ) - (u - sqrt(R^2 - h^2)) * sin(δ))
            function find_ray(u, v)
                lo, hi = -R * 0.9999, R * 0.9999
                for _ in 1:50
                    mid = (lo + hi) / 2
                    distance(mid, u, v) > 0 ? (lo = mid) : (hi = mid)
                end
                return (lo + hi) / 2
            end
            function dose(x, y)
                return sum(angles) do α
                    u, v = x * cos(α) + y * sin(α), -x * sin(α) + y * cos(α)
                    h = find_ray(u, v)
                    # rays per area
                    density = 2e-4 / abs(distance(h + 1e-4, u, v) - distance(h - 1e-4, u, v))
                    pattern(h, α) * density * exp(-μ * hypot(u - sqrt(R^2 - h^2), v - h))
                end
            end
            points = [(i, j) for i in -30:5:30, j in -30:5:30]
            exact = [dose(p...) for p in points]
            errors = map((1, 0.2)) do spacing
                h = -r:spacing:r
                geometry = RadonFlexibleCircle(N, h, n == 1 ? h : refracted.(h, n))
                # light which is absorbed by a pixel
                img = spacing .* backproject(pattern.(h, angles'), angles; geometry, μ=iszero(μ) ? nothing : μ)
                values = [img[(p .+ r .+ 1)...] for p in points]
                sqrt(sum(abs2, values .- exact) / sum(abs2, exact))
            end
            @test errors[1] < 0.04
            # the absorption is evaluated at the end of each pixel, so the dose is too small by a factor of `exp(-μ * 0.5)`
            @test errors[2] < 0.003 + 0.5 * μ
        end
    end

    @testset "Filtered backprojection" begin
        sz = (60, 90)
        X, Y = positions(sz)
        x = exp.(-((X .- 6).^2 .+ (Y .+ 20).^2) ./ (2 * 5^2)) .+ 0.5 .* exp.(-((X .+ 9).^2 .+ (Y .- 15).^2) ./ (2 * 7^2))
        geometry = RadonParallelRectangle(sz, -60:60)
        many_angles = range(0, π, 301)[1:end-1]
        reconstruction = backproject_filtered(radon(x, many_angles; geometry), many_angles; geometry)
        @test size(reconstruction) == sz
        # not normalized, and the mean value is not reconstructed by the ramp filter
        A = [ones(length(x)) vec(reconstruction)]
        @test A * (A \ vec(x)) ≈ vec(x) rtol=0.03
    end
end
