### A Pluto.jl notebook ###
# v1.1.2

#> [frontmatter]
#> title = "Tomographic Volumetric Additive Manufacturing"
#> description = "Optimize the light patterns of a 3D printer, including the refraction at the glass vial"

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

# ╔═╡ 179d107e-b3be-11ee-0a6c-49f1bf2a10fd
begin
	using Pkg
	Pkg.activate(".")
	Pkg.instantiate()
	using Revise
end

# ╔═╡ e3a3dc83-6536-445f-b56b-d8ad62cd9a85
using TestImages, RadonKA, ImageShow, ImageIO, Noise, PlutoUI, BenchmarkTools, CUDA, Zygote, IndexFunArrays, FileIO, NDTools, Plots, ProgressLogging, Optim

# ╔═╡ eb4b7177-4f93-4728-8c91-4ff6a86f40cf
md"# Load packages and check CUDA"

# ╔═╡ f3277f00-4162-43b2-98e0-53bcb508df1e
TableOfContents()

# ╔═╡ 42f31ceb-0f5d-46cc-b868-0314b41a5407
begin
	use_CUDA = Ref(CUDA.functional())
	var"@mytime" = use_CUDA[] ? CUDA.var"@time" : var"@time"
	togoc(x) = use_CUDA[] ? CuArray(x) : x
	togoc(x::AbstractArray{Float64}) = use_CUDA[] ? CuArray(Float32.(x)) : x
end

# ╔═╡ 78746412-00f2-40ad-9d24-e884d8dd7e77
md"""# CUDA is functional: $(CUDA.functional() ? "yes" : "no")"""

# ╔═╡ 980e9656-202d-4a47-837f-b2197fe5d3b4
md"# Load the JOSS logo as target"

# ╔═╡ f0d86933-5eab-4d86-8909-c51ab9ca99d9
joss = ImageShow.Gray.(load(download("https://upload.wikimedia.org/wikipedia/commons/thumb/9/94/JOSS.png/500px-JOSS.png")));

# ╔═╡ 36eab63f-5643-4b43-8e12-0f7d971c1040
begin
	background = select_region(joss .< 0.001, new_size=(660, 660))
	img = select_region(.-joss, new_size=(660, 660))
end;

# ╔═╡ fc049fbc-4ae7-4256-b39f-27fdff98d45a
target = togoc(Float32.((img .- background) .> 0.1));

# ╔═╡ a6bdc90f-3c10-4524-9892-6e976d556a95
simshow(Array(target))

# ╔═╡ 066664f7-9ae5-4a4d-b541-663067cea361
md"# Specify angles and the path of the rays

We consider that we have a vial with outer radius 7mm and an inner radius of 6.5mm. The vial has a refractive index of 1.5 whereas the resin has one of 1.48.

The full derivation of `distort_rays_vial` is linked in this [PDF](https://github.com/roflmaostc/RadonKA.jl/blob/main/docs/src/angle_derivation/refraction_inside_vial_resin.tex).
"

# ╔═╡ 5ef75bb5-5ab0-4e98-9026-a8e2c5b7833d
angles = togoc(range(0, 2f0 * π, 400));

# ╔═╡ 5aa03590-c552-410e-93aa-1e47dabd2f9e
N_s = size(target,1) - 1

# ╔═╡ 6b91d2bd-1170-4ce5-bb20-10d69f8cd6d7
md"`ray_startpoints` and `ray_endpoints` are the positions where each ray enters and leaves the resin."

# ╔═╡ 8f212882-5a4f-4915-a01a-9c7f342ea1ef
Rvial = 7f-3

# ╔═╡ 07ff2197-836d-4e9e-b716-4e0eacd89e6e
Rresin = 6.5f-3

# ╔═╡ 6deeaf05-1008-4f1e-bb33-2b74196c9d80
nvial = 1.5f0

# ╔═╡ b94f82e8-1c24-46a0-b3e9-f98a0e3e1c12
nresin = 1.48f0

# ╔═╡ 66a09fd3-545b-4456-be74-6593d2d15a28
radius_pixel = N_s/2f0

# ╔═╡ af83cb81-49b8-41f4-a24e-c1e33e76d925
function distort_rays_vial(y::T, Rₒ::T, Rᵢ::T, nvial::T, nresin::T) where T
	y, Rₒ, Rᵢ, nvial, nresin = 	Float64.((y, Rₒ, Rᵢ, nvial, nresin))

	if iszero(y)
		return zero(T), zero(T)
	end

	α = asin(y / Rₒ)
	β = asin(sin(α) / nvial)

	x = Rₒ * cos(β) - sqrt(Rₒ^2*(cos(β)^2 - 1) + Rᵢ^2) 

	ϵ = acos((-Rₒ^2 + x^2 + Rᵢ^2) / 2 / Rᵢ / x) - Float64(π) / 2

	β_ = sign(y) * (Float64(π) / 2 - ϵ)
	γ = asin(nvial * sin(β_) / nresin)
	
	δ₁ = α - β
	δ₂ = β_ - γ
	δ_ges = δ₁ + δ₂

	y_ = abs(Rᵢ * sin(γ))
	p = sqrt(Rₒ^2 - y_^2)

	η = - (asin(p / Rₒ) - sign(y) * (Float64(π)/2 - δ_ges))
	yf = Rₒ * sin(η)
	
	yi = 2 * p * sin(δ_ges) + yf
	
	return T(yi), T(yf)
end

# ╔═╡ 6721b65f-48ed-4dc7-99dd-c460bb124c1e
ray_points = distort_rays_vial.(range(-N_s/2f0 + 1f0, N_s / 2f0 - 1f0, N_s),
	radius_pixel, 
	radius_pixel / Rvial * Rresin, 
	nvial,
	nresin)

# ╔═╡ 76b4c0de-af7a-456e-8d49-04f10a0a17fb
ray_startpoints, ray_endpoints = map(first, ray_points), map(x->x[2], ray_points)

# ╔═╡ 4cdc5592-3b92-4e98-8718-d77dd939ebf1
md"## Ray distribution inside the vial"

# ╔═╡ dc22dead-1b83-4787-a147-9811136af085
sinogram = ones(length(ray_startpoints), 1);

# ╔═╡ e83be634-dde4-4ed4-9226-2ba895a84d15
geometry = RadonFlexibleCircle(size(target, 1), ray_startpoints, ray_endpoints)

# ╔═╡ 85b6e54c-3256-4ba8-9889-56be82de0203
simshow(Array(backproject(togoc(sinogram), togoc([0.0]); geometry, μ=0.01)), γ=0.6)

# ╔═╡ 5d55464f-c7d9-4e45-a1e7-907c2137be95
md"# Define the optimization algorithms
Both are based on this paper: 
[*Charles M. Rackson, Kyle M. Champley, Joseph T. Toombs, Erika J. Fong, Vishal Bansal, Hayden K. Taylor, Maxim Shusteff, Robert R. McLeod, Object-space optimization of tomographic reconstructions for additive manufacturing*](https://www.sciencedirect.com/science/article/abs/pii/S2214860421005212)
"

# ╔═╡ 834cd0f6-9be0-4589-82c0-ca0021911dd5
function make_fg!(fwd_operator, target, threshold)

	isobject = target .== 1
	notobject = target .== 0
	f = let fwd_operator=fwd_operator
		f(x) = begin
			fwd = fwd_operator(x)
			return (sum(abs2, max.(0, fwd[notobject] .- threshold[1])) +
					sum(abs2, max.(0, threshold[2] .- fwd[isobject])) +
					sum(abs2, max.(0, fwd[isobject] .- 1)))
		end
	end

	g! = let f=f
		g!(G, x) = begin
			if !isnothing(G)
				G .= Zygote.gradient(f, x)[1]
			end
		end
	end

	return f, g!
end

# ╔═╡ 697d4c7d-697b-452c-8a6a-25f2a1089529
# `buffer` and `sinogram` are overwritten, so no memory is allocated for the results
function iter!(buffer, sinogram, img, θs, μ; clip_sinogram=true, geometry)
	radon!(sinogram, img, θs; μ, geometry)

	if clip_sinogram
		sinogram .= max.(sinogram, 0)
	end
	
	backproject!(buffer, sinogram, θs; μ, geometry)
	buffer .= max.(buffer ./ maximum(buffer), 0)
	return buffer
end

# ╔═╡ 624858de-e7da-4e3c-91b5-6ab7b5e645d5
# see https://www.sciencedirect.com/science/article/abs/pii/S2214860421005212
function OSMO(img::AbstractArray{T}, θs, μ=nothing; 
			  thresholds=(0.65, 0.75), N_iter = 2,
				geometry) where T
	N = size(img, 1)
	guess = copy(img)

	notobject = togoc(iszero.(img))
	isobject = togoc(isone.(img))

	s = similar(img, (length(geometry.in_height), length(θs)))
	tmp = iter!(similar(img), s, guess, θs, μ; clip_sinogram=true, geometry)
	@progress for i in 1:N_iter
		guess[notobject] .-= max.(0, tmp[notobject] .- thresholds[1])
		iter!(tmp, s, guess, θs, μ; clip_sinogram=true, geometry)
		guess[isobject] .+= max.(0, thresholds[2] .- tmp[isobject])
	end
	
	printed = backproject(s, θs; μ, geometry)
	printed ./= maximum(printed)
	return guess, s, printed
end

# ╔═╡ 12e7c6b7-fcf3-44e4-9d80-785704d93cb5
fwd = x -> backproject(max.(0,x), angles; geometry)

# ╔═╡ 942e1cf7-a47b-43af-a460-1ea896a2c9b8
 f, g! = make_fg!(fwd, target, (0.65, 0.75))

# ╔═╡ d80f6c47-1c55-4a7e-9374-104806873a9a
md"# Run optimization
After the compilation, the gradient based optimization takes around 0.3s with a GPU (RTX 3060) and 2s with a 12 core multithreaded CPU.
200 iterations of OSMO take around 1.5s on the GPU.
"

# ╔═╡ be45bfe1-e91e-45eb-8902-62e8df0d8ac7
begin
	init0 = radon(target, angles);
	init0 .= 0
end;

# ╔═╡ e14a65c3-ece0-4d1e-96a7-9a9ab00001ad
@time res = Optim.optimize(f, g!, init0, LBFGS(),
                                 Optim.Options(iterations = 15,  
                                               store_trace=true))

# ╔═╡ 2ca8698e-3ff8-445c-a5e3-3a20d2e2afc3
@mytime a_object, patterns, printed = OSMO(target, angles, 1/350f0; N_iter=200,
							geometry)

# ╔═╡ ec528b63-95eb-430b-b683-04e207dd61f0
simshow(Float32.(Array(printed) .> 0.7), cmap=:turbo)

# ╔═╡ 43e4b941-b838-483d-9a8f-8897720f8b90
simshow(Array(printed), cmap=:turbo)

# ╔═╡ 45884ebb-a02d-446a-a7ca-05b8b4abc244
simshow(Array(fwd(res.minimizer)), cmap=:turbo)

# ╔═╡ 88895d8d-432e-4337-a51c-12ac4e4a4325
md"Index of the angle: $(@bind i Slider(1:length(angles), show_value=true))"

# ╔═╡ 61048e10-8e23-41a6-8c49-0b1a8c0adc24
simshow(Array(backproject(patterns[:, i:i], togoc(angles[i:i]); μ=1/350f0, geometry)), cmap=:turbo)

# ╔═╡ 21c0b369-a4b2-43ea-87b8-702474d88584
simshow(Array(patterns))

# ╔═╡ b53c8016-177f-4b1b-b07d-48cbd2b2fc65
function plot_histogram(target, object_printed, thresholds; yscale=:log10)
    plot_font = "Computer Modern"
    default(fontfamily=plot_font,
	    linewidth=2, framestyle=:box, label=nothing, grid=false)
	plot(object_printed[target .== 0], seriestype=:stephist, bins=(0.0:0.01:1), xlim=(0.0, 1.0), label="dose distribution void", ylabel="voxel count", xlabel="normalized intensity",  ylim=(10, 500000),  linewidth=1, legend=:topleft, yscale=yscale, size=(500, 300))
	plot!(object_printed[target .== 1], seriestype=:stephist, bins=(0.0:0.01:1), xlim=(0.0, 1.0), label="dose distribution object", ylabel="voxel count", xlabel="normalized intensity",  ylim=(10, 500000),  linewidth=1, legend=:topleft, yscale=yscale, size=(500, 300))
	plot!([thresholds[1], thresholds[1]], [1, 10000_000], label="lower threshold", linewidth=3)
	plot!([thresholds[2], thresholds[2]], [1, 10000_000], label="upper threshold", linewidth=3)
end

# ╔═╡ 4e3274ed-ad71-4568-a930-c50abe7c6bd5
plot_histogram(Array(target), Array(fwd(res.minimizer)), (0.65, 0.75))

# ╔═╡ 03223eb4-3c15-4899-93bf-5440fb6b5c7a
plot_histogram(Array(target), Array(printed), (0.65, 0.75))

# ╔═╡ d4ea65d0-03d7-4684-9f85-58a628518867
md"# Tomographic Volumetric Additive Manufacturing (3D printing)
In this 3D printing method, a rotating vial with a liquid resin is illuminated with light patterns. Where the absorbed dose is high enough, the resin gets solid.
The dose is the backprojection of the patterns. So we have to find patterns which are never negative, such that the dose is above a threshold 
within the object, and below another one everywhere else.

* the rays are refracted at the glass vial, which is described with `RadonFlexibleCircle`
* the patterns are optimized with a gradient based optimizer, and with the algorithm OSMO

See also [Refraction at a glass vial](https://roflmaostc.github.io/RadonKA.jl/dev/geometries/#Refraction-at-a-glass-vial) in the documentation.
"

# ╔═╡ 09208a65-0f3e-4dd3-902b-938b8743feb6
md"The dose of the void should be below the lower threshold, and the one of the object above the upper threshold.

Gradient based optimization:"

# ╔═╡ 99809225-3def-4a38-a12b-2b8f30b17d0b
md"The same with OSMO:"

# ╔═╡ 5387f613-76c4-48ae-8732-1cc007b37e14
md"The resin gets solid if the dose is above a threshold:"

# ╔═╡ 320094ea-d7a9-4ded-9749-1e2370c6a5b8
md"# Patterns
This is the sinogram of OSMO, each column is the light pattern for one angle:"

# ╔═╡ 4b4d8474-a3ea-484d-bbd0-334684e55160
md"The light within the resin for a single angle. The rays are stronger at the side where they enter, because of the absorption."

# ╔═╡ Cell order:
# ╟─d4ea65d0-03d7-4684-9f85-58a628518867
# ╟─f3277f00-4162-43b2-98e0-53bcb508df1e
# ╠═179d107e-b3be-11ee-0a6c-49f1bf2a10fd
# ╟─eb4b7177-4f93-4728-8c91-4ff6a86f40cf
# ╠═e3a3dc83-6536-445f-b56b-d8ad62cd9a85
# ╠═42f31ceb-0f5d-46cc-b868-0314b41a5407
# ╟─78746412-00f2-40ad-9d24-e884d8dd7e77
# ╟─980e9656-202d-4a47-837f-b2197fe5d3b4
# ╠═f0d86933-5eab-4d86-8909-c51ab9ca99d9
# ╠═36eab63f-5643-4b43-8e12-0f7d971c1040
# ╠═fc049fbc-4ae7-4256-b39f-27fdff98d45a
# ╠═a6bdc90f-3c10-4524-9892-6e976d556a95
# ╟─066664f7-9ae5-4a4d-b541-663067cea361
# ╠═5ef75bb5-5ab0-4e98-9026-a8e2c5b7833d
# ╠═5aa03590-c552-410e-93aa-1e47dabd2f9e
# ╟─6b91d2bd-1170-4ce5-bb20-10d69f8cd6d7
# ╠═8f212882-5a4f-4915-a01a-9c7f342ea1ef
# ╠═07ff2197-836d-4e9e-b716-4e0eacd89e6e
# ╠═6deeaf05-1008-4f1e-bb33-2b74196c9d80
# ╠═b94f82e8-1c24-46a0-b3e9-f98a0e3e1c12
# ╠═66a09fd3-545b-4456-be74-6593d2d15a28
# ╠═6721b65f-48ed-4dc7-99dd-c460bb124c1e
# ╠═76b4c0de-af7a-456e-8d49-04f10a0a17fb
# ╠═af83cb81-49b8-41f4-a24e-c1e33e76d925
# ╟─4cdc5592-3b92-4e98-8718-d77dd939ebf1
# ╠═dc22dead-1b83-4787-a147-9811136af085
# ╠═e83be634-dde4-4ed4-9226-2ba895a84d15
# ╠═85b6e54c-3256-4ba8-9889-56be82de0203
# ╟─5d55464f-c7d9-4e45-a1e7-907c2137be95
# ╠═834cd0f6-9be0-4589-82c0-ca0021911dd5
# ╠═697d4c7d-697b-452c-8a6a-25f2a1089529
# ╠═624858de-e7da-4e3c-91b5-6ab7b5e645d5
# ╠═b53c8016-177f-4b1b-b07d-48cbd2b2fc65
# ╠═12e7c6b7-fcf3-44e4-9d80-785704d93cb5
# ╠═942e1cf7-a47b-43af-a460-1ea896a2c9b8
# ╟─d80f6c47-1c55-4a7e-9374-104806873a9a
# ╠═be45bfe1-e91e-45eb-8902-62e8df0d8ac7
# ╠═e14a65c3-ece0-4d1e-96a7-9a9ab00001ad
# ╟─09208a65-0f3e-4dd3-902b-938b8743feb6
# ╠═4e3274ed-ad71-4568-a930-c50abe7c6bd5
# ╠═45884ebb-a02d-446a-a7ca-05b8b4abc244
# ╟─99809225-3def-4a38-a12b-2b8f30b17d0b
# ╠═2ca8698e-3ff8-445c-a5e3-3a20d2e2afc3
# ╠═03223eb4-3c15-4899-93bf-5440fb6b5c7a
# ╠═43e4b941-b838-483d-9a8f-8897720f8b90
# ╟─5387f613-76c4-48ae-8732-1cc007b37e14
# ╠═ec528b63-95eb-430b-b683-04e207dd61f0
# ╟─320094ea-d7a9-4ded-9749-1e2370c6a5b8
# ╠═21c0b369-a4b2-43ea-87b8-702474d88584
# ╟─4b4d8474-a3ea-484d-bbd0-334684e55160
# ╟─88895d8d-432e-4337-a51c-12ac4e4a4325
# ╠═61048e10-8e23-41a6-8c49-0b1a8c0adc24
