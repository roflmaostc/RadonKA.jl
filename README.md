# RadonKA.jl
A simple and fast Radon and adjoint Radon (backproject) transform implementation using [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl).
It offers multithreading and CUDA support, and is **faster than all other libraries we tested** for 3D arrays with parallel beams in `Float32`, see [Performance](#performance).

#### ⚠️ This package is still very young. I would be happy to receive any feedback or if we can improve anything, just open an issue! ⚠️

<a  href="docs/src/assets/logo.png"><img src="docs/src/assets/logo.png"  width="200"></a>

[![Build Status](https://github.com/roflmaostc/RadonKA.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/roflmaostc/RadonKA.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/roflmaostc/RadonKA.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/roflmaostc/RadonKA.jl) [![Documentation for stable version](https://img.shields.io/badge/docs-stable-blue.svg)](https://roflmaostc.github.io/RadonKA.jl/stable) [![Documentation for development version](https://img.shields.io/badge/docs-main-blue.svg)](https://roflmaostc.github.io/RadonKA.jl/dev)


# Quick Overview
* [x] 2D and 3D arrays, on CPUs and GPUs (tested on `CPU()` and `CUDABackend()`)
* [x] parallel rays, fan beams, cone beams and arbitrary rays where the start and end points can be specified, see the [geometries](https://roflmaostc.github.io/RadonKA.jl/dev/geometries/)
* [x] full images of any size, or only the part within a circle
* [x] attenuated `radon` and `backproject` with constant or spatially varying absorption `μ`, see this [paper](https://iopscience.iop.org/article/10.1088/0266-5611/17/1/309/meta) as reference
* [x] different weights for each ray
* [x] `radon` and `backproject` are exact adjoints and support [automatic differentiation](https://roflmaostc.github.io/RadonKA.jl/dev/tutorial/#Automatic-differentiation) with Zygote, Enzyme, Mooncake, ForwardDiff and ReverseDiff
* [x] in-place versions `radon!` and `backproject!`

Start with the [**Quick start**](https://roflmaostc.github.io/RadonKA.jl/dev/quickstart/). If you want to know how it works inside, see the [developer guide](https://roflmaostc.github.io/RadonKA.jl/dev/developer/overview/).

# Performance
RadonKA.jl is faster than all of these libraries for 3D arrays with parallel beams and `Float32`. This is the speed-up of RadonKA.jl:

| | Hardware | Radon | Backprojection |
|:---|:---|---:|---:|
| [torch-radon](https://github.com/carterbox/torch-radon) | GPU | 2.2x | 1.9x |
| [ASTRA](https://github.com/astra-toolbox/astra-toolbox) | GPU | 2.5x | 2.0x |
| [TIGRE](https://github.com/CERN/TIGRE) | GPU | 3.6x | 2.1x |
| [LEAP](https://github.com/LLNL/LEAP) | GPU | 7.0x | 3.3x |
| [ASTRA](https://github.com/astra-toolbox/astra-toolbox) | CPU, 1 thread | 23x | 16x |
| [scikit-image](https://scikit-image.org) | CPU, 1 thread | 60x | 22x |

Volume of size `(512, 512, 100)` with 500 angles on a NVIDIA GeForce RTX 3060 and an AMD Ryzen 9 5900X.
Exceptions on the GPU: for fan and cone beams, our Radon transform is the fastest (or about equal to ASTRA), but the backprojection of torch-radon, and of ASTRA and TIGRE for cone beams, is faster. 
They are approximations, and RadonKA.jl is the fastest one with an exact adjoint.
With half precision (`Float16`), torch-radon is up to 1.6x faster than RadonKA.jl with `Float32` for parallel beams.

For tomographic printing with absorption, RadonKA.jl calculates the dose 49x (index matched) or 18x (glass vial with refraction) faster than [Dr.TVAM](https://github.com/rgl-epfl/drtvam) 
with one sample per pixel, and its adjoint 5x faster. Dr.TVAM can simulate more physical effects like scattering.

See the [benchmark](https://roflmaostc.github.io/RadonKA.jl/dev/benchmark/) for all results, and the folder [`benchmark`](benchmark) to run it.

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
<a  href="docs/src/assets/sinogram.png"><img src="docs/src/assets/sinogram.png"  width="300"></a>
<a  href="docs/src/assets/radonka_backproject.png"><img src="docs/src/assets/radonka_backproject.png"  width="308"></a>

# Examples
See the [tutorial](https://roflmaostc.github.io/RadonKA.jl/dev/tutorial/) and the [notebooks](https://roflmaostc.github.io/RadonKA.jl/dev/notebooks/), e.g. about 
the different geometries, the reconstruction of a CT dataset with an optimizer, or 3D printing with Tomographic Volumetric Additive Manufacturing.
To run the notebooks, download this repository and do the following in your REPL:
```julia
julia> cd("examples/")

julia> using Pkg; Pkg.activate("."); Pkg.instantiate()

julia> using Pluto; Pluto.run()
```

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


# Development
See [Contributing](https://roflmaostc.github.io/RadonKA.jl/dev/developer/contributing/) for the tests and benchmarks.
File an [issue](https://github.com/roflmaostc/RadonKA.jl/issues) on [GitHub](https://github.com/roflmaostc/RadonKA.jl) if you encounter any problems.
You can also join [my conference room](https://epfl.zoom.us/my/wechsler). Give me a minute to join!

# Similar packages

## Python
[TIGRE](https://github.com/CERN/TIGRE), [ASTRA](https://github.com/astra-toolbox/astra-toolbox) and [LEAP](https://github.com/LLNL/LEAP) offer more functionality for classic CT problems, like helical scans, iterative reconstruction algorithms and volumes which are larger than the memory of the GPU.
[torch-radon](https://github.com/carterbox/torch-radon) (maintained fork) has a PyTorch interface. Its backprojection of fan and cone beams is faster than ours, but not the exact adjoint.
See the [benchmark](https://roflmaostc.github.io/RadonKA.jl/dev/benchmark/) for a comparison.


## Julia
There is [Sinograms.jl](https://github.com/JuliaImageRecon/Sinograms.jl) and the [JuliaImageRecon](https://github.com/JuliaImageRecon) organization.
No arbitrary geometries can be specified. And also no attenuated Radon transform is possible.

## Matlab
Matlab has built-in a `radon` and `iradon(...,'linear','none');` transform which is similar to our lightweight API. However, no CUDA acceleration, no 3D arrays and no attenuated Radon transform.
