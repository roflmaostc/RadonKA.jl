# Notebooks
All examples are [Pluto.jl](https://plutojl.org/) notebooks in the folder [`examples`](https://github.com/roflmaostc/RadonKA.jl/tree/main/examples).
You can read them in the browser, or run them on your computer to use the sliders and to change the code. 
They use a GPU if CUDA.jl finds one, but they also run without it.

## How to run them
Clone the repository, and start Julia in the folder `examples`:
```julia
julia> using Pkg; Pkg.activate("."); Pkg.instantiate()

julia> using Pluto; Pluto.run()
```
A browser opens, where you can select a notebook. The first start takes some minutes because all packages are installed.

The notebooks use the packages of this folder. So a single downloaded notebook, or its URL in Pluto, does not work without the folder.

## Radon transform and backprojection
![sinogram, backprojection and filtered backprojection](assets/notebook_radon.png)

The main functions with an image and a small 3D array, on the CPU and on the GPU. It also shows the in-place versions and images which are not quadratic.

[Read it in the browser](https://roflmaostc.github.io/RadonKA.jl/notebooks/0_example_radon_backproject.html) | [Source code](https://github.com/roflmaostc/RadonKA.jl/blob/main/examples/0_example_radon_backproject.jl)

## Geometries, weights and absorption
![path of the rays for all geometries](assets/notebook_geometries.png)

The path of the rays for all geometries, from parallel rays to cone beams. Change the numbers and see what happens. The same examples are explained in [Geometries, Weights and Absorption](geometries.md).

[Read it in the browser](https://roflmaostc.github.io/RadonKA.jl/notebooks/1_documentation_different_geometries.html) | [Source code](https://github.com/roflmaostc/RadonKA.jl/blob/main/examples/1_documentation_different_geometries.jl)

## Reconstruction with an optimizer
![filtered backprojection, optimizer and ground truth](assets/notebook_optimizer.png)

Reconstruct an image from a noisy sinogram with a gradient based optimizer and a regularizer. The image shows the filtered backprojection, the result of the optimizer, and the ground truth.

[Read it in the browser](https://roflmaostc.github.io/RadonKA.jl/notebooks/2_CT_with_optimizer.html) | [Source code](https://github.com/roflmaostc/RadonKA.jl/blob/main/examples/2_CT_with_optimizer.jl)

## Spatially varying absorption
![absorption, backprojection and result of the optimizer](assets/notebook_absorption.png)

A ring (left) absorbs most of the light, so the backprojection fails (center). An optimizer can still reconstruct the image (right), because `radon` includes the absorption.

[Read it in the browser](https://roflmaostc.github.io/RadonKA.jl/notebooks/3_spatially_varying_absorption.html) | [Source code](https://github.com/roflmaostc/RadonKA.jl/blob/main/examples/3_spatially_varying_absorption.jl)

## Tomographic Volumetric Additive Manufacturing
![target, rays within the vial and the dose](assets/notebook_printing.png)

Optimize the light patterns of a 3D printer, where the rays are refracted at a glass vial. The image shows the target, the rays within the vial and the resulting dose.

[Read it in the browser](https://roflmaostc.github.io/RadonKA.jl/notebooks/4_Tomographic_Volumetric_Additive_Manufacturing_with_Refraction.html) | [Source code](https://github.com/roflmaostc/RadonKA.jl/blob/main/examples/4_Tomographic_Volumetric_Additive_Manufacturing_with_Refraction.jl)

## How the kernels work
![a ray and the length within each pixel](assets/notebook_kernels.png)

For experts: follow a ray through the pixels, write a small Radon transform with its adjoint, and compare both with RadonKA.jl. The theory is in the [developer guide](developer/algorithms.md).

[Read it in the browser](https://roflmaostc.github.io/RadonKA.jl/notebooks/5_how_the_kernels_work.html) | [Source code](https://github.com/roflmaostc/RadonKA.jl/blob/main/examples/5_how_the_kernels_work.jl)

## For developers
[`99_docs_example.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/examples/99_docs_example.jl) creates the images and measures the times of the [Tutorial](tutorial.md).
