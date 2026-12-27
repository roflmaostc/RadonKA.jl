# RadonKA.jl
```@raw html
<a  href="assets/logo.png"><img src="assets/logo.png"  width="150" alt="Logo of RadonKA.jl"></a>
```

A simple and fast Radon and adjoint Radon (backproject) transform for CPUs and GPUs, based on 
[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl).
The rays can be parallel, a fan or cone beam, or completely arbitrary, and they can be attenuated by absorption.

```julia
using RadonKA

sinogram = radon(img, angles)
img_backproject = backproject(sinogram, angles)
img_filtered = backproject_filtered(sinogram, angles)
```
![Image, sinogram, backprojection and filtered backprojection](assets/home_overview.png)

From left to right: `img`, `sinogram`, `img_backproject` and `img_filtered`.

## Installation
Requires at least Julia 1.10. For NVIDIA GPUs, additionally install [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl).
```julia
julia> ]add RadonKA
```

## Where to start?
* [Quick start](quickstart.md): the most important functions with images
* [Tutorial](tutorial.md) and [Geometries, Weights and Absorption](geometries.md): all features in detail
* [Notebooks](notebooks.md): interactive examples with Pluto.jl
* [Benchmark](benchmark.md): comparison with ASTRA, torch-radon, TIGRE and others
* [Developer guide](developer/overview.md): how the package works inside, and how to change it
* [Function Docstrings](functions.md)

## Features

| | |
|:---|:---|
| Arrays | 2D and 3D, real, complex and integer, on the CPU (multithreaded) or on the GPU |
| Parallel rays | [`RadonParallelCircle`](@ref) (default), [`RadonParallelRectangle`](@ref) for full images of any size |
| Fan beams and arbitrary rays in 2D | [`RadonFlexibleCircle`](@ref), [`RadonFlexibleRectangle`](@ref) |
| Cone beams and arbitrary rays in 3D | [`RadonFlexibleCone`](@ref) |
| Attenuated Radon transform | constant or spatially varying [absorption](geometries.md#Absorption) `μ`, see this [paper](https://iopscience.iop.org/article/10.1088/0266-5611/17/1/309/meta) |
| Weights | one for each ray, see [Weights](geometries.md#Weights) |
| Adjoint | `backproject` is the exact adjoint of `radon` |
| Automatic differentiation | Zygote, Enzyme, Mooncake, ForwardDiff and ReverseDiff, see the [tutorial](tutorial.md#Automatic-differentiation) |
| No allocation of the result | [`radon!`](@ref) and [`backproject!`](@ref) |

Only `CPU()` and `CUDABackend()` are tested, but the other backends of KernelAbstractions.jl should work too.

## Development
File an [issue](https://github.com/roflmaostc/RadonKA.jl/issues) on [GitHub](https://github.com/roflmaostc/RadonKA.jl) if you encounter any problems.
See [Contributing](developer/contributing.md) if you want to change something.

## Citation
This package was created as part of scientific work. Please consider citing it :)
```bibtex
@article{Wechsler:24,
      author = {Felix Wechsler and Carlo Gigli and Jorge Madrid-Wolff and Christophe Moser},
      journal = {Opt. Express},
      keywords = {3D printing; Computed tomography; Liquid crystal displays; Material properties; Ray tracing; Refractive index},
      number = {8},
      pages = {14705--14712},
      publisher = {Optica Publishing Group},
      title = {Wave optical model for tomographic volumetric additive manufacturing},
      volume = {32},
      month = {Apr},
      year = {2024},
      url = {https://opg.optica.org/oe/abstract.cfm?URI=oe-32-8-14705},
      doi = {10.1364/OE.521322},
      }
```
