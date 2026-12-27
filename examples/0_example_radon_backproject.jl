### A Pluto.jl notebook ###
# v1.1.2

#> [frontmatter]
#> title = "Radon transform and backprojection"
#> description = "The main functions of RadonKA.jl on CPUs and GPUs"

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

# ╔═╡ 4eb3148e-8f8b-11ee-3cfe-854d3bd5cc80
begin
	using Pkg
	Pkg.activate(".")
	Pkg.instantiate()
	using Revise
end

# ╔═╡ b336e55e-0be4-422f-b48a-0a2242cb0915
using RadonKA

# ╔═╡ 1311e853-c4cd-42bb-8bf3-5e0d564bf9c5
using IndexFunArrays, ImageShow, Plots, ImageIO, PlutoUI, TestImages

# ╔═╡ 03bccb92-b47f-477a-9bdb-74cc404da690
using CUDA

# ╔═╡ 6f6c8d28-5a54-440e-9b7a-52e1fce959ab
md"# Load packages
On the first run, Julia is going to install some packages automatically. So start this notebook and give it some minutes to install all packages. 
No worries, any future runs will be much faster to start!
"

# ╔═╡ ef92457a-87c0-43bf-a046-9fe82afbbe13
begin
	use_CUDA = Ref(CUDA.functional())
	var"@mytime" = use_CUDA[] ? CUDA.var"@time" : var"@time"
	"""
		togoc(x)

	Stands for "to GPU or CPU". In case you have a GPU, it moves the array to the GPU.
	In case CUDA is not functional, it will just leave it on the CPU
	"""
	togoc(x) = use_CUDA[] ? CuArray(x) : x
end

# ╔═╡ f5e2024b-deaf-4344-b610-a4b956abbfaa
md""" ## CUDA
Thanks to Julia multiple dispatch and [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) our code can run on CUDA GPUs.
Big reconstructions run 5-20 times faster on a CUDA GPU!

Your CUDA is functional: **$(use_CUDA[])**
"""

# ╔═╡ 810aebe4-2c6e-4ba6-916b-9e4306df33c9
TableOfContents()

# ╔═╡ d25c1381-baf1-429b-8150-622b8f731d83
md"# Example image"

# ╔═╡ 54208d78-cf55-41d7-b4bf-6d1ab4927bbb
begin
	N = 512
	N_z = 20
	# a box and a cylinder, and a test image in the first slice
	img = box(Float32, (N, N, N_z), (N ÷ 4, N ÷ 4, 20), offset=(N ÷ 2 + 60, N ÷ 2 - 50, N_z ÷ 2)) |> collect
	img .+= rr2(Float32, (N, N, N_z), offset=(180, 210, N_z ÷ 2)) .< 30^2
	img[:, :, 1] .= testimage("resolution_test_512")
end;

# ╔═╡ 1393d029-66be-40aa-a2f9-f31317222575
img_c = togoc(img);

# ╔═╡ 8be220a4-293d-411d-bbce-e39b64780814
md"# Radon transform"

# ╔═╡ b8618268-0892-4abc-ae26-e25e41d07968
angles = range(0f0, 2π, 1000)[begin:end-1]

# ╔═╡ 135e728b-efd8-44bc-81d9-6a2244ce4c31
angles_c = togoc(angles);

# ╔═╡ d2cc6fc6-135b-4c4a-8453-9c5bf9e4a24f
@mytime sinogram = radon(img, angles);

# ╔═╡ dc14103d-993c-402f-a8b5-a35843f3f4ac
@mytime sinogram_c = radon(img_c, angles_c);

# ╔═╡ 783f05e0-2640-4ecd-8c19-1c15a99ee294
md"Slice: $(@bind i_z Slider(1:N_z, show_value=true))"

# ╔═╡ 01b4b8f8-37d5-425f-975e-ebb3890d8624
simshow(img[:, :, i_z])

# ╔═╡ db2676fd-3305-408f-93b4-08a3d04fdd02
sinogram ≈ Array(sinogram_c)

# ╔═╡ 1a931e03-6a29-4c3e-b66f-bc1b5936a6f4
simshow(sinogram[:, :, i_z])

# ╔═╡ 3d584d94-b88f-4738-a470-7db1fb3fb996
simshow(Array(sinogram_c[:, :, i_z]))

# ╔═╡ edbf1577-0fd4-4261-bd04-499bc1a0debd
md"# Backprojection (adjoint Radon transform)"

# ╔═╡ 7e27da5a-1b04-4d4c-8c62-eaffa7f4f9ce
@time img_backproject = backproject(sinogram, angles);

# ╔═╡ 4e367035-eb2f-4dfa-9646-7c182a111c49
md"Use this slider to add more and more angles to the backprojection:"

# ╔═╡ b9bf49a0-7320-4269-9a6a-ac2533ab5fde
md"Number of angles: $(@bind angle_limit Slider(1:size(sinogram, 2), default=size(sinogram, 2), show_value=true))"

# ╔═╡ 93a7ab4a-b2dc-4fc2-bf69-66e6d615103f
@mytime img_backproject_c = backproject(sinogram_c[:, begin:angle_limit, :], angles_c[begin:angle_limit]);

# ╔═╡ 52a86ed8-4504-4d9e-9ea6-6aeaf8540406
md"Slice: $(@bind i_z3 Slider(1:N_z, show_value=true))"

# ╔═╡ 9d7c41db-adb5-4da2-98ae-96e967c1056e
simshow(Array(img_backproject_c[:, :, i_z3]))

# ╔═╡ 81b07387-ede6-4a66-8260-8605cd978ede
md"# Filtered backprojection
This reconstructs the image from the sinogram."

# ╔═╡ 32b15077-5e09-4693-8f12-3b2029fe63cc
@mytime img_filtered = backproject_filtered(sinogram_c, angles_c);

# ╔═╡ bc6e2d40-fcd1-4d7b-8f96-3d4d9e4336de
md"Slice: $(@bind i_z4 Slider(1:N_z, show_value=true))"

# ╔═╡ eee184e3-8d5d-42fb-81fb-a5d7e59a083a
simshow(Array(img_filtered[:, :, i_z4]))

# ╔═╡ a29be556-174a-4ec5-962d-9fdf203d51aa
img_backproject ≈ Array(img_backproject_c)

# ╔═╡ 5b2bc679-6b89-4723-8b48-f14a4666b48c
md"# In-place versions
`radon!` and `backproject!` store the result in an existing array. 
On a GPU this isn't faster, but it saves memory if they are called many times, for example within an optimization.
"

# ╔═╡ 4e5f7adc-3c53-4478-948b-9bdb35783f87
begin
	sinogram_buffer = similar(sinogram_c)
	img_buffer = similar(img_c)
end;

# ╔═╡ ffca8bc2-8311-47aa-a05d-edbb4046e21c
@mytime radon!(sinogram_buffer, img_c, angles_c);

# ╔═╡ 8df525a9-20bb-4631-ad4f-688f813d6112
@mytime backproject!(img_buffer, sinogram_buffer, angles_c);

# ╔═╡ 965b4cfe-3415-479d-9896-c1638c87f796
sinogram_buffer ≈ sinogram_c

# ╔═╡ 1eccd015-644a-4691-b416-c946be73d8ea
md"# Full image
By default, only the part within a circle is considered and the image has to be quadratic. 
With `RadonParallelRectangle` the full image is used, and it can have any size. 
See the [notebook about geometries](https://github.com/roflmaostc/RadonKA.jl/blob/main/examples/1_documentation_different_geometries.jl) for more.
"

# ╔═╡ 52bf70ab-0445-4294-b65e-2b5bedb4c49a
begin
	img_rectangle = img[1:350, :, 1]
	geometry_rectangle = RadonParallelRectangle(size(img_rectangle))
	sinogram_rectangle = radon(img_rectangle, angles; geometry=geometry_rectangle)
	filtered_rectangle = backproject_filtered(sinogram_rectangle, angles; geometry=geometry_rectangle)
	[simshow(img_rectangle) simshow(filtered_rectangle)]
end

# ╔═╡ db5b5fab-8f4d-4e27-9da1-494c73cf256d
md"# Radon transform and backprojection
This notebook shows the main functions of RadonKA.jl with an image and a small 3D array:

* `radon` and `backproject` on the CPU, and on the GPU if there is one
* `backproject_filtered` to reconstruct the image
* the in-place versions `radon!` and `backproject!`
* images which are not quadratic

See also the [tutorial](https://roflmaostc.github.io/RadonKA.jl/dev/tutorial/) in the documentation.
"

# ╔═╡ 73ab4876-7734-47c1-87fd-e805ec99108d
md"Both results are the same:"

# ╔═╡ 309d6b79-965e-4a32-9ae4-45508201e2bd
md"With all angles, the results of CPU and GPU are the same:"

# ╔═╡ Cell order:
# ╟─db5b5fab-8f4d-4e27-9da1-494c73cf256d
# ╟─810aebe4-2c6e-4ba6-916b-9e4306df33c9
# ╟─6f6c8d28-5a54-440e-9b7a-52e1fce959ab
# ╠═4eb3148e-8f8b-11ee-3cfe-854d3bd5cc80
# ╠═b336e55e-0be4-422f-b48a-0a2242cb0915
# ╠═1311e853-c4cd-42bb-8bf3-5e0d564bf9c5
# ╟─f5e2024b-deaf-4344-b610-a4b956abbfaa
# ╠═03bccb92-b47f-477a-9bdb-74cc404da690
# ╟─ef92457a-87c0-43bf-a046-9fe82afbbe13
# ╟─d25c1381-baf1-429b-8150-622b8f731d83
# ╠═54208d78-cf55-41d7-b4bf-6d1ab4927bbb
# ╠═1393d029-66be-40aa-a2f9-f31317222575
# ╟─783f05e0-2640-4ecd-8c19-1c15a99ee294
# ╟─01b4b8f8-37d5-425f-975e-ebb3890d8624
# ╟─8be220a4-293d-411d-bbce-e39b64780814
# ╠═b8618268-0892-4abc-ae26-e25e41d07968
# ╠═135e728b-efd8-44bc-81d9-6a2244ce4c31
# ╠═d2cc6fc6-135b-4c4a-8453-9c5bf9e4a24f
# ╠═dc14103d-993c-402f-a8b5-a35843f3f4ac
# ╠═1a931e03-6a29-4c3e-b66f-bc1b5936a6f4
# ╠═3d584d94-b88f-4738-a470-7db1fb3fb996
# ╟─73ab4876-7734-47c1-87fd-e805ec99108d
# ╠═db2676fd-3305-408f-93b4-08a3d04fdd02
# ╟─edbf1577-0fd4-4261-bd04-499bc1a0debd
# ╠═7e27da5a-1b04-4d4c-8c62-eaffa7f4f9ce
# ╟─4e367035-eb2f-4dfa-9646-7c182a111c49
# ╟─b9bf49a0-7320-4269-9a6a-ac2533ab5fde
# ╠═93a7ab4a-b2dc-4fc2-bf69-66e6d615103f
# ╟─52a86ed8-4504-4d9e-9ea6-6aeaf8540406
# ╠═9d7c41db-adb5-4da2-98ae-96e967c1056e
# ╟─309d6b79-965e-4a32-9ae4-45508201e2bd
# ╠═a29be556-174a-4ec5-962d-9fdf203d51aa
# ╟─81b07387-ede6-4a66-8260-8605cd978ede
# ╠═32b15077-5e09-4693-8f12-3b2029fe63cc
# ╟─bc6e2d40-fcd1-4d7b-8f96-3d4d9e4336de
# ╠═eee184e3-8d5d-42fb-81fb-a5d7e59a083a
# ╟─5b2bc679-6b89-4723-8b48-f14a4666b48c
# ╠═4e5f7adc-3c53-4478-948b-9bdb35783f87
# ╠═ffca8bc2-8311-47aa-a05d-edbb4046e21c
# ╠═8df525a9-20bb-4631-ad4f-688f813d6112
# ╠═965b4cfe-3415-479d-9896-c1638c87f796
# ╟─1eccd015-644a-4691-b416-c946be73d8ea
# ╠═52bf70ab-0445-4294-b65e-2b5bedb4c49a
