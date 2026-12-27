### A Pluto.jl notebook ###
# v1.1.2

#> [frontmatter]
#> title = "How the kernels work"
#> description = "Follow a ray, write your own Radon transform and compare it with RadonKA.jl"

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 5bc8fbbc-bde5-4099-8164-d8399f767c45
begin
	using Pkg
	Pkg.activate(".")
	Pkg.instantiate()
end

# ╔═╡ d76d4330-f144-4bea-b0c1-1fdecb91ce37
using RadonKA, PlutoUI, Plots, LinearAlgebra, Random

# ╔═╡ 87b0b125-ec1d-4da0-a6eb-8c9ebd69fe29
TableOfContents()

# ╔═╡ c6a53877-7733-4bdb-9721-0dff076ce2ef
md"# How the kernels work
RadonKA.jl calculates how long each ray is within each pixel. This notebook does the same with a few lines of simple code: 

* follow a ray through the image
* the Radon transform and its adjoint
* the backprojection as a loop over the pixels, which is much faster on a GPU
* cumulative sums for cone beams

The real kernels evaluate the same formulas. They only organize the memory in a better way, 
see [How the kernels work](https://roflmaostc.github.io/RadonKA.jl/dev/developer/algorithms/) in the documentation.

The sliders only work if you run the notebook, not on the website.
"

# ╔═╡ 0d464138-a623-4255-bfc1-ea36f17fd374
md"# 1. Follow a ray
The image has `N × N` pixels, and the pixel `(i, j)` covers the range from `i - 0.5` to `i + 0.5`, and from `j - 0.5` to `j + 0.5`. 
A ray has an angle `α` and a distance `h` to the center.

* The ray follows its *dominant* axis, which is the one with the larger component of the direction. One step is one row of pixels.
* Within one row, the ray moves by at most one pixel along the other axis. So it touches **at most two pixels**.
* The length within the row is always the same. We only have to split it between both pixels.

All positions are calculated from the index of the row, so rounding errors don't accumulate.
"

# ╔═╡ 5f2dd97f-1cfb-40f6-a827-688de6a16a3b
"""
	trace(f, N, α, h)

Call `f(i, j, length)` for each pixel `(i, j)` which is hit by the ray with the angle `α` and the distance `h` to the center.
"""
function trace(f, N, α, h)
	s, c = sincos(α)
	center = N ÷ 2 + 1
	# The ray follows the axis p, the other one is q
	swap = abs(s) > abs(c)
	dp, dq = swap ? (s, c) : (c, s)
	p₀, q₀ = swap ? (h * c, -h * s) : (-h * s, h * c)
	slope = dq / dp
	# length of the ray within one row
	len = 1 / abs(dp)

	for p in 1:N
		# where the ray enters and leaves the row
		q₁ = center + q₀ + slope * (p - 0.5 - center - p₀)
		lo, hi = minmax(q₁, q₁ + slope)
		q = floor(Int, lo + 0.5)
		# fraction of the length which is already in the next pixel
		w = hi > q + 0.5 ? (hi - q - 0.5) / (hi - lo) : 0.0
		for (qᵢ, l) in ((q, (1 - w) * len), (q + 1, w * len))
			if l > 0 && 1 ≤ qᵢ ≤ N
				swap ? f(qᵢ, p, l) : f(p, qᵢ, l)
			end
		end
	end
end

# ╔═╡ 617959ce-3f1f-45a8-9e52-71007814e8a2
md"Angle in degrees: $(@bind α_deg Slider(0:1:180, default=33, show_value=true))"

# ╔═╡ 3fd42359-92ed-4f45-9a1a-fe878b33e968
md"Distance `h` to the center: $(@bind h Slider(-4:0.1:4, default=1.2, show_value=true))"

# ╔═╡ 687c966c-377b-4aa2-bb2e-db20035b7399
md"Row: $(@bind row Slider(1:9, default=4, show_value=true))"

# ╔═╡ de11cc9d-ea95-4c21-ae9c-82b1478c281d
begin
	N_grid = 9
	lengths = zeros(N_grid, N_grid)
	trace((i, j, l) -> lengths[i, j] += l, N_grid, deg2rad(α_deg), h)
end

# ╔═╡ c30d8b76-28db-425e-a3b2-29f1c4069545
function plot_ray(lengths, α, h, row)
	N = size(lengths, 1)
	s, c = sincos(α)
	center = N ÷ 2 + 1
	plt = heatmap(1:N, 1:N, lengths', c=cgrad([:white, "#2a78d6"]), clim=(0, 1.5), aspect_ratio=1, size=(560, 500),
				  xlim=(0.5, N + 0.5), ylim=(0.5, N + 0.5), xticks=1:N, yticks=1:N, xlabel="i", ylabel="j", 
				  title="Length of the ray within each pixel", titlefontsize=11, legend=false, colorbar=true, grid=false)
	vline!(plt, 0.5:N+0.5, color=:gray80, linewidth=1)
	hline!(plt, 0.5:N+0.5, color=:gray80, linewidth=1)
	# the current row along the dominant axis
	box = [row - 0.5, row + 0.5, row + 0.5, row - 0.5, row - 0.5], [0.5, 0.5, N + 0.5, N + 0.5, 0.5]
	plot!(plt, (abs(s) > abs(c) ? reverse(box) : box)..., color="#eb6834", linewidth=3)
	t = [-2N, 2N]
	plot!(plt, center .- h * s .- t .* c, center .+ h * c .- t .* s, color=:black, linewidth=2)
	for I in findall(>(0.005), lengths)
		annotate!(plt, I[1], I[2] - 0.3, text(string(round(lengths[I], digits=2)), 8, :black))
	end
	return plt
end

# ╔═╡ 9e30691c-2386-42ea-926a-1e48cc11d357
plot_ray(lengths, deg2rad(α_deg), h, row)

# ╔═╡ 21da8978-206f-4c66-b1e0-c07e9e115e4b
md"The orange box is one row along the dominant axis, it contains at most two blue pixels. The sum of both numbers is the same for each row 
which is completely within the image:"

# ╔═╡ 015c33b2-df14-41aa-b8eb-18b900745130
1 / max(abs(sind(α_deg)), abs(cosd(α_deg)))

# ╔═╡ f5cae3bf-3729-4619-860a-3cab359eeefb
md"# 2. Radon transform and backprojection
The Radon transform *collects* the values along each ray, and the backprojection *distributes* a value along each ray. 
Both use the same lengths.
"

# ╔═╡ 2a9eba0c-df56-4d80-aa75-9159fb7ff337
function my_radon(img, angles, heights)
	sinogram = zeros(length(heights), length(angles))
	for (k, α) in enumerate(angles), (r, h) in enumerate(heights)
		trace((i, j, l) -> sinogram[r, k] += l * img[i, j], size(img, 1), α, h)
	end
	return sinogram
end

# ╔═╡ 32ea6928-f623-4bf2-904b-74ba4a0fe75d
function my_backproject(sinogram, angles, heights, N)
	img = zeros(N, N)
	for (k, α) in enumerate(angles), (r, h) in enumerate(heights)
		trace((i, j, l) -> img[i, j] += l * sinogram[r, k], N, α, h)
	end
	return img
end

# ╔═╡ a02fdaa1-ad86-4c44-a049-548e8a0a8c96
begin
	N = 64
	heights = -50:50
	angles = range(0.1, 2π, 90)
	geometry = RadonParallelRectangle(N, heights)

	Random.seed!(42)
	x = rand(N, N)
	y = rand(length(heights), length(angles))
end;

# ╔═╡ f7f35634-f0e3-4d97-ae81-d66d346c6e2b
md"Both are the same as in RadonKA.jl:"

# ╔═╡ f7108e96-f770-4226-b266-aa3bb0cde917
my_radon(x, angles, heights) ≈ radon(x, angles; geometry)

# ╔═╡ 0585a01c-4c7d-4df0-a21a-ef57e4cc4132
my_backproject(y, angles, heights, N) ≈ backproject(y, angles; geometry)

# ╔═╡ ef901b93-2a7c-4880-aa37-53915c76f18a
md"## Are they adjoint?
If ``A`` is the Radon transform, the backprojection is ``A^T``. Then ``\\langle A x, y \\rangle = \\langle x, A^T y \\rangle`` for all images ``x`` and sinograms ``y``.
Optimizers need this, otherwise the gradient is wrong. In RadonKA.jl it's exact up to rounding errors:
"

# ╔═╡ 54f46a69-10ac-4f00-8389-2dfc254cb864
dot(radon(x, angles; geometry), y), dot(x, backproject(y, angles; geometry))

# ╔═╡ 960d5a8f-9a65-4aaf-9141-25844d25deb3
md"# 3. Backprojection as a loop over the pixels
In `my_backproject`, several rays write to the same pixel. On a GPU, all rays are processed in parallel, so this requires *atomic* operations, which are slow.
It's faster to ask the opposite question: *Which rays hit this pixel?* Then each pixel is written only once.

For parallel rays, the length of a ray within a pixel only depends on the distance to the center of the pixel. The function is a trapezoid:
"

# ╔═╡ b52a43ab-ad8d-494a-9892-139600ddb74d
# `d` is the distance of the ray to the center of the pixel
function pixel_length(d, α)
	# avoid the division by zero, if the ray is parallel to an axis
	s, c = max.(abs.(sincos(α)), 1e-12)
	return clamp((s + c) / 2 - abs(d), 0, min(s, c)) / (s * c)
end

# ╔═╡ 5af84e6b-4f59-4727-90e6-d8e6568068b9
md"Angle in degrees: $(@bind α₂_deg Slider(0:1:180, default=25, show_value=true))"

# ╔═╡ b2489191-7b12-4dc5-8e5a-3a26d18a669a
md"Position of the pixel between two rays: $(@bind offset Slider(0:0.05:1, default=0.3, show_value=true))"

# ╔═╡ 78f845f5-7b31-40df-af4d-4c8650d7d13f
begin
	d = -1.6:0.005:1.6
	rays = filter(d -> abs(d) ≤ 1.6, (-3:3) .+ offset)
	plot(d, pixel_length.(d, deg2rad(α₂_deg)), color="#2a78d6", linewidth=2, label="length within the pixel", size=(600, 320), 
		 ylim=(0, 1.6), xlabel="distance of the ray to the center of the pixel", ylabel="length", grid=false, legend=:topright, bottom_margin=3Plots.mm)
	scatter!(rays, pixel_length.(rays, deg2rad(α₂_deg)), color="#eb6834", markersize=6, markerstrokewidth=0, label="rays")
end

# ╔═╡ 419521fe-0e97-4cf3-ad16-34b4b4653252
md"If the distance between the rays is one pixel, at most two of them hit the pixel. We only need to look at the two closest ones:"

# ╔═╡ f3001cee-05da-4467-b063-13fff9a01fe8
function my_backproject_pixels(sinogram, angles, heights, N)
	img = zeros(N, N)
	center = N ÷ 2 + 1
	for j in 1:N, i in 1:N
		value = 0.0
		for (k, α) in enumerate(angles)
			s, c = sincos(α)
			# position of the pixel on the detector
			v = -s * (i - center) + c * (j - center)
			r = floor(Int, v - first(heights)) + 1
			for rᵢ in (r, r + 1)
				if rᵢ in eachindex(heights)
					value += pixel_length(heights[rᵢ] - v, α) * sinogram[rᵢ, k]
				end
			end
		end
		img[i, j] = value
	end
	return img
end

# ╔═╡ 677fd139-d84a-4d3a-9b8e-8fb2bff29101
my_backproject_pixels(y, angles, heights, N) ≈ backproject(y, angles; geometry)

# ╔═╡ 6b384309-c9a9-47a6-8c8f-95ef04a012e8
md"This is still the exact adjoint and not an approximation. If the rays aren't parallel, RadonKA.jl creates a lookup table
which stores the rays close to each position.
"

# ╔═╡ d75b1e24-9419-4f4d-a059-7bdc5dbe4409
md"# 4. Cumulative sums for cone beams
In a cone beam, many rays can hit the same voxel, because the pixels of the detector are small close to the source. 
The time would increase with the number of rays.

Consider all voxels above one pixel of the image. The rays pass this column with different heights and slopes. 
Instead of adding the rays for each voxel, we calculate the sum of all rays below each *boundary* between two voxels. 
The value of a voxel is the difference of two such sums:
"

# ╔═╡ b52fa53c-0bf6-4ef7-b3ec-28d00252f615
md"Number of rays: $(@bind n_rays Slider(5:36, default=24, show_value=true))"

# ╔═╡ f453324e-f486-4b73-9fab-a8272e50bd4e
begin
	n_voxels = 8
	# The rays start at a point at the left. At the center of the pixel they are at these heights, the pixel has the width 1
	ray_heights = range(0.17, n_voxels - 0.21, n_rays)
	ray_slopes = (ray_heights .- 3.6) ./ 20
	ray_values = 1 .+ sin.(1:n_rays)
end;

# ╔═╡ 3eff8b3f-c177-4113-9e78-2196324f3e81
begin
	plt = plot(size=(420, 420), xlim=(-0.5, 0.5), ylim=(0, n_voxels), xticks=[-0.5, 0, 0.5], yticks=0:n_voxels, grid=false, 
			   xlabel="within the pixel", ylabel="z", legend=false)
	hline!(plt, 0:n_voxels, color=:gray70)
	for (z, m) in zip(ray_heights, ray_slopes)
		plot!(plt, [-0.5, 0.5], [z - m / 2, z + m / 2], color="#2a78d6", linewidth=1.5)
	end
	plt
end

# ╔═╡ 76531737-f129-48c6-91ca-4dc4edfde416
# add each ray to all voxels: the fraction of the ray which is between z and z + 1
function column_simple(values, heights, slopes, n_voxels)
	fraction_below(z, k) = clamp(0.5 + (z - heights[k]) / abs(slopes[k]), 0, 1)
	return [sum(values[k] * (fraction_below(z + 1, k) - fraction_below(z, k)) for k in eachindex(values)) for z in 0:n_voxels-1]
end

# ╔═╡ e488b6c8-5ad3-4a32-8332-f05a58296818
function column_cumulative(values, heights, slopes, n_voxels)
	# sum of the rays 1:k-1
	cumulative = [0; cumsum(values)]
	function rays_below(z)
		# the closest ray to the boundary. All rays before this one are below
		k = clamp(round(Int, (z - first(heights)) / step(heights)) + 1, 1, length(values))
		# this ray can cross the boundary
		fraction = clamp(0.5 + (z - heights[k]) / abs(slopes[k]), 0, 1)
		return cumulative[k] + fraction * values[k]
	end
	boundaries = rays_below.(0:n_voxels)
	return diff(boundaries)
end

# ╔═╡ 767d5274-c68d-4b5d-803a-960a8652dbd0
column_cumulative(ray_values, ray_heights, ray_slopes, n_voxels) ≈ column_simple(ray_values, ray_heights, ray_slopes, n_voxels)

# ╔═╡ c7eec61b-bf97-43c0-96fa-bb7b1ba95a54
md"`column_cumulative` loads two values per boundary, independent of the number of rays. 
Here at most one ray crosses each boundary, the kernels also handle a few more. If there are too many, they follow the rays instead, as in `my_backproject`.
"

# ╔═╡ 4bbdbb01-dc14-4d57-9e07-30b3cc170c31
md"# What is missing?
The code above is correct but slow. RadonKA.jl additionally

* stores a second, transposed copy of the image. So neighbouring rays always access neighbouring memory
* processes several slices at once, because they share the same geometry
* splits the image into parts which fit into the cache
* includes the weights and the absorption `μ`

The [documentation for developers](https://roflmaostc.github.io/RadonKA.jl/dev/developer/overview/) explains the details and where to find the code.
"

# ╔═╡ Cell order:
# ╟─c6a53877-7733-4bdb-9721-0dff076ce2ef
# ╠═5bc8fbbc-bde5-4099-8164-d8399f767c45
# ╠═d76d4330-f144-4bea-b0c1-1fdecb91ce37
# ╟─87b0b125-ec1d-4da0-a6eb-8c9ebd69fe29
# ╟─0d464138-a623-4255-bfc1-ea36f17fd374
# ╠═5f2dd97f-1cfb-40f6-a827-688de6a16a3b
# ╟─617959ce-3f1f-45a8-9e52-71007814e8a2
# ╟─3fd42359-92ed-4f45-9a1a-fe878b33e968
# ╟─687c966c-377b-4aa2-bb2e-db20035b7399
# ╠═de11cc9d-ea95-4c21-ae9c-82b1478c281d
# ╟─c30d8b76-28db-425e-a3b2-29f1c4069545
# ╠═9e30691c-2386-42ea-926a-1e48cc11d357
# ╟─21da8978-206f-4c66-b1e0-c07e9e115e4b
# ╠═015c33b2-df14-41aa-b8eb-18b900745130
# ╟─f5cae3bf-3729-4619-860a-3cab359eeefb
# ╠═2a9eba0c-df56-4d80-aa75-9159fb7ff337
# ╠═32ea6928-f623-4bf2-904b-74ba4a0fe75d
# ╠═a02fdaa1-ad86-4c44-a049-548e8a0a8c96
# ╟─f7f35634-f0e3-4d97-ae81-d66d346c6e2b
# ╠═f7108e96-f770-4226-b266-aa3bb0cde917
# ╠═0585a01c-4c7d-4df0-a21a-ef57e4cc4132
# ╟─ef901b93-2a7c-4880-aa37-53915c76f18a
# ╠═54f46a69-10ac-4f00-8389-2dfc254cb864
# ╟─960d5a8f-9a65-4aaf-9141-25844d25deb3
# ╠═b52a43ab-ad8d-494a-9892-139600ddb74d
# ╟─5af84e6b-4f59-4727-90e6-d8e6568068b9
# ╟─b2489191-7b12-4dc5-8e5a-3a26d18a669a
# ╠═78f845f5-7b31-40df-af4d-4c8650d7d13f
# ╟─419521fe-0e97-4cf3-ad16-34b4b4653252
# ╠═f3001cee-05da-4467-b063-13fff9a01fe8
# ╠═677fd139-d84a-4d3a-9b8e-8fb2bff29101
# ╟─6b384309-c9a9-47a6-8c8f-95ef04a012e8
# ╟─d75b1e24-9419-4f4d-a059-7bdc5dbe4409
# ╟─b52fa53c-0bf6-4ef7-b3ec-28d00252f615
# ╠═f453324e-f486-4b73-9fab-a8272e50bd4e
# ╠═3eff8b3f-c177-4113-9e78-2196324f3e81
# ╠═76531737-f129-48c6-91ca-4dc4edfde416
# ╠═e488b6c8-5ad3-4a32-8332-f05a58296818
# ╠═767d5274-c68d-4b5d-803a-960a8652dbd0
# ╟─c7eec61b-bf97-43c0-96fa-bb7b1ba95a54
# ╟─4bbdbb01-dc14-4d57-9e07-30b3cc170c31
