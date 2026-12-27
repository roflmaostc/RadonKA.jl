# Comparison with ASTRA, scikit-image and SciPy. The results of these libraries are stored in `references.toml`, 
# so Python is not required. See `references.py` how they were created.
using TOML

@testset "Other libraries" begin
    references = TOML.parsefile(joinpath(@__DIR__, "references.toml"))
    # stored row by row
    matrix(rows) = [rows[i][j] for i in eachindex(rows), j in eachindex(rows[1])]
    relative_error(a, b) = sqrt(sum(abs2, a .- b) / sum(abs2, b))

    # same operator: intersection length of each ray with each pixel. ASTRA only supports Float32
    @testset "ASTRA, exact" begin
        astra = references["astra"]
        angles, img = Float64.(astra["angles"]), matrix(astra["img"])
        sinogram = permutedims(matrix(astra["sinogram"]))
        n = size(sinogram, 1)
        heights = (1:n) .- (n + 1) / 2
        center = (size(img) .+ 1) ./ 2
        parallel = RadonParallelRectangle(size(img), heights; center)
        fan = RadonFlexibleRectangle(size(img), zeros(n), astra["spacing"] .* heights; center, distance=(astra["source"], astra["detector"]))
        for (name, geometry) in ["parallel" => parallel, "fan" => fan], T in [Float32, Float64]
            @test relative_error(radon(T.(img), T.(angles); geometry), permutedims(matrix(astra[name]["radon"]))) < 1e-5
            @test relative_error(backproject(T.(sinogram), T.(angles); geometry), matrix(astra[name]["backproject"])) < 1e-5
        end
    end

    smooth = references["smooth"]
    N = Int(smooth["N"])
    x = (1:N) .- (N ÷ 2 + 1)
    img = [sum(a * exp(-((x - x₀)^2 + (y - y₀)^2) / (2σ^2)) for (a, x₀, y₀, σ) in smooth["blobs"]) for x in x, y in x]

    # they rotate and interpolate the image
    @testset "$library, approximate" for library in ["scikit-image", "scipy"]
        for geometry in [RadonParallelCircle(N, x), RadonParallelRectangle(N, x)]
            @test relative_error(radon(img, Float64.(smooth["angles"]); geometry), permutedims(matrix(smooth[library]["radon"]))) < 3e-3
        end
    end

    @testset "scikit-image, filtered backprojection" begin
        angles = Float64.(smooth["fbp_angles"])
        inside = [hypot(x, y) < N ÷ 2 - 2 for x in x[1:4:end], y in x[1:4:end]]
        fbp = matrix(smooth["scikit-image"]["fbp"])[inside]
        geometry = RadonParallelCircle(N, x)
        reconstruction = backproject_filtered(radon(img, angles; geometry), angles; geometry)[1:4:end, 1:4:end][inside]
        # `backproject_filtered` is not normalized, and the mean value is not reconstructed by the ramp filter
        A = [ones(length(fbp)) reconstruction]
        @test relative_error(A * (A \ fbp), fbp) < 0.03
    end
end
