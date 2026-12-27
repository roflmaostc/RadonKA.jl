### A Pluto.jl notebook ###
# v1.1.2

#> [frontmatter]
#> title = "Images of the tutorial"
#> description = "Creates the images and measures the times of the tutorial"

using Markdown
using InteractiveUtils

# ╔═╡ 985b045c-91f0-11ee-1053-79ebc2227cf8
begin
	using Pkg
	Pkg.activate(".")
	Pkg.instantiate()
	using Revise
end

# ╔═╡ 9054a2a8-0998-4e3d-a796-aeac419d072e
using RadonKA, ImageShow, ImageIO, TestImages, Zygote, PlutoUI

# ╔═╡ 6822a6b2-4735-4f1c-a7a1-149075139237
TableOfContents()

# ╔═╡ 25a6820f-9eb0-42b7-97e8-9561c0465cd5
using CUDA

# ╔═╡ dcb889cb-72ae-473c-a7f5-9d803b3a4811
img = Float32.(testimage("resolution_test_512"));

# ╔═╡ fab34ee8-45c4-4895-a36f-786416ff3e11
simshow(img)

# ╔═╡ 4177b5ed-020d-4d86-abb8-e8b1f66763fd
angles = range(0f0, 2f0π, 500)[begin:end-1]

# ╔═╡ 304dc63a-1aa0-43d2-b600-c994a272e349
@time sinogram = radon(img, angles);

# ╔═╡ 08e2c129-c7cd-4ea7-b183-a58b3383b991
simshow(sinogram)

# ╔═╡ 451af1b2-c840-4ae8-935f-eb7965e7104b
@time img_backproject = backproject(sinogram, angles);

# ╔═╡ 42c42599-96b4-4a69-bbbd-5602cca700f4
[simshow(img) simshow(img_backproject)]

# ╔═╡ ebd1170c-84ea-420d-a2e1-9afe0acb637b
@time img_filtered = backproject_filtered(sinogram, angles);

# ╔═╡ 00756bf0-e309-4991-84a8-4afed5cdfa93
simshow(img_filtered)

# ╔═╡ e0dd78cb-b577-4cc3-b11a-0c44459f7eb9
md"# Rectangular images"

# ╔═╡ 0f740fe6-b699-4cd9-832d-d2c5417fa5dd
begin
	img_rectangle = img[1:350, :]
	geometry = RadonParallelRectangle(size(img_rectangle))
	sinogram_rectangle = radon(img_rectangle, angles; geometry)
	img_rectangle_filtered = backproject_filtered(sinogram_rectangle, angles; geometry)
	[simshow(img_rectangle) simshow(img_rectangle_filtered)]
end

# ╔═╡ 94a88f26-cd1c-4392-9b9f-45b1fe64c1b9
md"# Automatic differentiation"

# ╔═╡ 39dee822-c222-418e-b61a-cfac1dd457b8
import DifferentiationInterface as DI

# ╔═╡ 8760b9a8-1531-446b-81fd-59619245c227
loss(x, sinogram, angles) = sum(abs2, radon(x, angles) .- sinogram)

# ╔═╡ 9db5970b-f114-45b3-b8e2-61820d91c48e
function reconstruct(sinogram, angles; iterations=100, step=2f-6)
	x = zero(backproject(sinogram, angles))
	for _ in 1:iterations
		x .-= step .* DI.gradient(loss, DI.AutoZygote(), x, DI.Constant(sinogram), DI.Constant(angles))
	end
	return x
end

# ╔═╡ b21d0bc1-8afc-4fa2-aa9c-30f56dc3d409
simshow(reconstruct(sinogram, angles))

# ╔═╡ 27832381-d7fb-478a-bae8-3b7917b2f849
md"# 3D arrays and CUDA
The cells with CUDA only run if there is a GPU."

# ╔═╡ a439bca4-a807-4fde-a5fd-86e6ef4fb6ea
has_GPU = CUDA.functional()

# ╔═╡ 32d23869-db0a-494e-978d-7d781f57c6e8
if has_GPU
	img_c = CuArray(img)
	radon(img_c, angles)
	CUDA.@time radon(img_c, angles)
end;

# ╔═╡ fddabb94-810e-4540-ace5-8a1da4937d5f
volume = randn(Float32,(512, 512, 512));

# ╔═╡ 0f6068c5-8e28-4a40-99e2-0899ae42d333
@time radon(volume, angles);

# ╔═╡ e4a33a2e-cfce-493a-a74a-61a1105369c4
if has_GPU
	volume_c = CuArray(volume)
	radon(volume_c, angles)
	CUDA.@time radon(volume_c, angles)
end;

# ╔═╡ f45cadf3-005e-4b7a-997a-4d4ef638b698
md"# In-place version"

# ╔═╡ a636865f-3304-4bab-8515-7cafa6f8955c
if has_GPU
	sinogram_volume = similar(volume_c, (511, length(angles), size(volume_c, 3)))
	radon!(sinogram_volume, volume_c, angles)
	CUDA.@time radon!(sinogram_volume, volume_c, angles)
end;

# ╔═╡ 15c1d2df-a996-4aef-812d-0ea67ff12229
md"# Images and times of the tutorial
This notebook creates the images and measures the times of the [tutorial](https://roflmaostc.github.io/RadonKA.jl/dev/tutorial/). It's mainly for developers. The 3D arrays need around 1 GB of memory.
"

# ╔═╡ Cell order:
# ╟─15c1d2df-a996-4aef-812d-0ea67ff12229
# ╟─6822a6b2-4735-4f1c-a7a1-149075139237
# ╠═985b045c-91f0-11ee-1053-79ebc2227cf8
# ╠═9054a2a8-0998-4e3d-a796-aeac419d072e
# ╠═dcb889cb-72ae-473c-a7f5-9d803b3a4811
# ╠═fab34ee8-45c4-4895-a36f-786416ff3e11
# ╠═4177b5ed-020d-4d86-abb8-e8b1f66763fd
# ╠═304dc63a-1aa0-43d2-b600-c994a272e349
# ╠═08e2c129-c7cd-4ea7-b183-a58b3383b991
# ╠═451af1b2-c840-4ae8-935f-eb7965e7104b
# ╠═42c42599-96b4-4a69-bbbd-5602cca700f4
# ╠═ebd1170c-84ea-420d-a2e1-9afe0acb637b
# ╠═00756bf0-e309-4991-84a8-4afed5cdfa93
# ╟─e0dd78cb-b577-4cc3-b11a-0c44459f7eb9
# ╠═0f740fe6-b699-4cd9-832d-d2c5417fa5dd
# ╟─94a88f26-cd1c-4392-9b9f-45b1fe64c1b9
# ╠═39dee822-c222-418e-b61a-cfac1dd457b8
# ╠═8760b9a8-1531-446b-81fd-59619245c227
# ╠═9db5970b-f114-45b3-b8e2-61820d91c48e
# ╠═b21d0bc1-8afc-4fa2-aa9c-30f56dc3d409
# ╟─27832381-d7fb-478a-bae8-3b7917b2f849
# ╠═25a6820f-9eb0-42b7-97e8-9561c0465cd5
# ╠═a439bca4-a807-4fde-a5fd-86e6ef4fb6ea
# ╠═32d23869-db0a-494e-978d-7d781f57c6e8
# ╠═fddabb94-810e-4540-ace5-8a1da4937d5f
# ╠═0f6068c5-8e28-4a40-99e2-0899ae42d333
# ╠═e4a33a2e-cfce-493a-a74a-61a1105369c4
# ╟─f45cadf3-005e-4b7a-997a-4d4ef638b698
# ╠═a636865f-3304-4bab-8515-7cafa6f8955c
