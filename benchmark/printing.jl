# Tomographic volumetric printing, see `printing.py` for the same with Dr.TVAM.
# If `printing.py` was started before, the dose of both programs is compared.
#
#   julia --project=benchmark -t auto benchmark/printing.jl [cuda|amdgpu] [full]

include("common.jl")

const N, Nz, N_angles = full ? (511, 100, 500) : (255, 16, 200)
const μ = 1 / (0.7f0 * N)
const angles = collect(Float32, 2π .* (0:N_angles-1) ./ N_angles)
const r = (N - 1) ÷ 2

# straight rays
index_matched() = RadonParallelCircle(N, -r:r)

# Glass vial in air: parallel rays are refracted at the outer surface. Glass and resin have the same refractive index.
function vial(n=1.5)
    # radius of the resin and of the vial
    R, R_vial = r + 0.5, r + 0.5 + 0.02 * N
    n_pixels = 2 * round(Int, 1.02 * N / 2) + 1
    h = (1:n_pixels) .- (n_pixels + 1) / 2
    # change of the direction, and distance of the refracted ray to the center
    δ = asin.(h ./ R_vial) .- asin.(h ./ R_vial ./ n)
    b = h ./ n
    half_chord = sqrt.(R^2 .- b .^ 2)
    in_height = b .* cos.(δ) .+ half_chord .* sin.(δ)
    out_height = b .* cos.(δ) .- half_chord .* sin.(δ)
    return RadonFlexibleCircle(N, clamp.(in_height, -r, r), clamp.(out_height, -r, r))
end

# relative difference of the dose of a smooth pattern within the vial. The scale is arbitrary because Dr.TVAM considers the 
# reflection at the surface
function compare(name, geometry)
    file = joinpath(@__DIR__, "results", "drtvam_$(replace(name, " " => "_"))_$N.dose")
    isfile(file) || return "-"
    dose_drtvam = Float64.(reshape(reinterpret(Float32, read(file)), N, N))
    n = length(geometry.in_height)
    h = (1:n) .- (n + 1) / 2
    pattern = Float32.((1 .+ 0.6 .* cos.(18 .* h ./ N .+ 3 .* angles')) .* exp.(-(h ./ (0.35 * N)) .^ 4))
    dose = Float64.(Array(backproject(to_device(pattern), angles; geometry, μ)))
    inside = [hypot(x, y) < 0.93r for x in -r:r, y in -r:r]
    a, b = dose[inside], dose_drtvam[inside]
    return @sprintf("%.2f %%", 100 * norm(a .* (dot(a, b) / dot(a, a)) .- b) / norm(b))
end

println("$(size_name(N, Nz)), $N_angles angles, Float32, $(device_name())\n")
println("| Geometry | Print | Adjoint | Difference to Dr.TVAM |")
println("|----------|-------|---------|-----------------------|")
if enough_memory(N, Nz)
    for (name, geometry) in ["index matched" => index_matched(), "vial" => vial()]
        patterns = to_device(rand(Float32, length(geometry.in_height), N_angles, Nz))
        # absorbed energy per volume
        t_print = minimum_time(() -> μ .* backproject(patterns, angles; geometry, μ))
        dose = to_device(rand(Float32, N, N, Nz))
        t_adjoint = minimum_time(() -> radon(dose, angles; geometry, μ))
        println("| $name | $(format(t_print)) | $(format(t_adjoint)) | $(compare(name, geometry)) |")
    end
end
