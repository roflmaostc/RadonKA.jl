# Compares `radon` and `backproject` with the straightforward reference implementation in `src/reference.jl` (version 0.6.3)
# for all geometries, without absorption, with a constant and with an array.
#
#   julia --project=benchmark -t auto benchmark/geometries.jl [cuda|amdgpu] [full]

include("common.jl")

format(t_old, t_new) = "$(format(t_old)) → $(format(t_new)) ($(@sprintf("%.2g", t_old / t_new))x)"

# parallel rays which are refracted at a cylinder, so they cross each other
function vial(N; n=1.5)
    r = (N - 1) ÷ 2
    h = -r:r
    δ = asin.(h ./ r) .- asin.(h ./ r ./ n)
    b, c = h ./ n, sqrt.(r^2 .- (h ./ n).^2)
    clamped(x) = clamp.(x, -r, r)
    return RadonFlexibleCircle(N, clamped(b .* cos.(δ) .+ c .* sin.(δ)), clamped(b .* cos.(δ) .- c .* sin.(δ)))
end

function geometries(N)
    r = (N - 1) ÷ 2
    return ["RadonParallelCircle" => RadonParallelCircle(N, -r:r),
            "RadonFlexibleCircle" => RadonFlexibleCircle(N, -r:r, 0.5 .* (-r:r)),
            "RadonFlexibleCircle, vial" => vial(N),
            "RadonParallelRectangle" => RadonParallelRectangle(N, -r:r),
            "RadonFlexibleRectangle" => RadonFlexibleRectangle(N, -r:r, 0.5 .* (-r:r))]
end

function benchmark(N, Nz)
    println("$(size_name(N, Nz)), $n_angles angles, Float32, $(device_name())\n")
    println("| Geometry | `μ` | Radon | Backprojection |")
    println("|----------|-----|-------|----------------|")
    x = to_device(rand(Float32, N, N, Nz))
    angles = to_device(collect(range(0f0, 2f0π, n_angles)))
    μ_array = to_device(fill(1f-3, N, N, Nz))
    for (name, geometry) in geometries(N), (name_μ, μ) in ["-" => nothing, "constant" => 1f-3, "array" => μ_array]
        y = radon(x, angles; geometry, μ)
        t_radon = minimum_time(() -> radon(x, angles; geometry, μ))
        t_backproject = minimum_time(() -> backproject(y, angles; geometry, μ))
        # the reference only supports circles
        if geometry isa RadonKA.RadonCircle
            t_radon_reference = minimum_time(() -> RadonKA._radon_reference(x, angles, geometry, μ))
            t_backproject_reference = minimum_time(() -> RadonKA._backproject_reference(y, angles, geometry, μ))
            println("| $name | $name_μ | $(format(t_radon_reference, t_radon)) | $(format(t_backproject_reference, t_backproject)) |")
        else
            println("| $name | $name_μ | $(format(t_radon)) | $(format(t_backproject)) |")
        end
    end
end

for (N, Nz) in sizes
    enough_memory(N, Nz) && benchmark(N, Nz)
    free_memory()
    println()
end
