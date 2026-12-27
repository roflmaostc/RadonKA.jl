# RadonKA.jl
A simple and fast Radon and adjoint Radon (backproject) transform implementation using [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl).

```@raw html
<a  href="assets/logo.png"><img src="assets/logo.png"  width="200"></a>
```

[![Build Status](https://github.com/roflmaostc/RadonKA.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/roflmaostc/RadonKA.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/roflmaostc/RadonKA.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/roflmaostc/RadonKA.jl) [![Documentation for stable version](https://img.shields.io/badge/docs-stable-blue.svg)](https://roflmaostc.github.io/RadonKA.jl/stable) [![Documentation for development version](https://img.shields.io/badge/docs-main-blue.svg)](https://roflmaostc.github.io/RadonKA.jl/dev)


# Quick Overview
* [x] 2D and 3D arrays
* [x] parallel rays (`?RadonParallelCircle`)
* [x] arbitrary rays where the start and end point can be specified, e.g. fan beams (`?RadonFlexibleCircle`)
* [x] cone beams and arbitrary rays in 3D, specified by 2D start and end points (`?RadonFlexibleCone`)
* [x] full images of any size, not only the part within a circle (`?RadonParallelRectangle`, `?RadonFlexibleRectangle`)
* [x] attenuated `radon` and `backproject`, see the parameter `μ` and this [paper](https://iopscience.iop.org/article/10.1088/0266-5611/17/1/309/meta) as reference
* [x] different weights for each ray
* [x] runs on CPUs and GPUs, based on [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) (tested on `CPU()` and `CUDABackend()`)
* [x] `radon` and `backproject` are exact adjoints and support automatic differentiation with Zygote, Enzyme, Mooncake, ForwardDiff, ReverseDiff and [DifferentiationInterface.jl](https://github.com/JuliaDiff/DifferentiationInterface.jl), see the [tutorial](tutorial.md#Automatic-differentiation)
* [x] in-place versions `radon!` and `backproject!`
* [x] high performance, see the [benchmark](benchmark.md)
* [x] simple and extensible API

# Installation
Requires at least Julia 1.10. For NVIDIA GPUs, additionally install [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl).
```julia
julia> ]add RadonKA
```

# Simple use
```julia
using RadonKA, ImageShow, ImageIO, TestImages

img = Float32.(testimage("resolution_test_512"))
angles = range(0f0, 2f0π, 500)[begin:end-1]

# 0.015926 seconds
@time sinogram = radon(img, angles);
# 0.017100 seconds
@time img_backproject = backproject(sinogram, angles);

simshow(sinogram)
simshow(img_backproject)

using CUDA
img_c = CuArray(img)
# 0.000568 seconds
CUDA.@time sinogram_c = radon(img_c, angles);
# 0.001142 seconds
CUDA.@time backproject(sinogram_c, angles);
```

```@raw html
<a  href="assets/sinogram.png"><img src="assets/sinogram.png"  width="300"></a>
<a  href="assets/radonka_backproject.png"><img src="assets/radonka_backproject.png"  width="308"></a>
```

# Examples
See either the [documentation](https://roflmaostc.github.io/RadonKA.jl/dev/tutorial).
Otherwise, this [example](https://github.com/roflmaostc/RadonKA.jl/blob/main/examples/0_example_radon_backproject.jl) shows the main features, including CUDA support.
There is one tutorial about [Gradient Descent optimization](https://github.com/roflmaostc/RadonKA.jl/blob/main/examples/2_CT_with_optimizer.jl).
Another one covers how the Radon transform is used in [Volumetric Additive Manufacturing](https://github.com/roflmaostc/RadonKA.jl/blob/main/examples/4_Tomographic_Volumetric_Additive_Manufacturing_with_Refraction.jl).

# Development
File an [issue](https://github.com/roflmaostc/RadonKA.jl/issues) on [GitHub](https://github.com/roflmaostc/RadonKA.jl) if you encounter any problems.

# Citation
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
