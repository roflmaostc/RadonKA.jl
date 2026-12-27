# Overview
This part is for everybody who wants to understand or change the code. For the usage of the package see the [Tutorial](../tutorial.md).

* This page: how the code is organized, and which method is selected
* [How the kernels work](algorithms.md): the algorithms with figures
* [What we learned](findings.md): experiments, what limits the performance, and what did not work
* [Contributing](contributing.md): tests, benchmarks, and how to add a geometry

All functions on these pages are internal and can change without a breaking release.

## From `radon` to a kernel
`radon`, `backproject` and their in-place versions share the same path:

1. **`radon(img, angles; geometry, μ)`** handles the keyword arguments. A 2D array is reshaped to a 3D array with one slice.
2. **`_radon(img, angles, geometry, μ)`** has only positional arguments. All rules for automatic differentiation are defined for this function. 
   It allocates the sinogram, and handles other element types: integers are converted with `float`, and complex arrays are split into real and imaginary part.
3. **`_radon!(sinogram, img, angles, geometry, μ)`** checks the sizes, copies the angles and weights to the device, and selects a method. `radon!` starts here.
4. **`_radon_packed!`**, **`_radon_direct!`** or **`_radon_cone!`** allocate the buffers and launch the kernels of KernelAbstractions.jl.

It is the same for `backproject`, `_backproject` and `_backproject!`. The function `_backproject_method` returns the method and its additional arguments.

All methods evaluate the same operator, the intersection length of each ray with each pixel. They return the same result up to rounding errors, so the selection only matters for the performance.

## Files
| File | Content |
|:---|:---|
| [`geometry.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/geometry.jl) | all geometries, and the sizes of the image and the sinogram |
| [`radon.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/radon.jl), [`backproject.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/backproject.jl) | API, docstrings and the selection of the method |
| [`backproject_filtered.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/backproject_filtered.jl) | filter in Fourier space, followed by `backproject` |
| [`rays.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/rays.jl) | ray driven methods: geometry of a ray, absorption, and the loop along the ray. Also the buffers which are used by the other files |
| [`bands.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/bands.jl) | ray driven backprojection for CPUs, each task updates its own part of the image |
| [`pixels.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/pixels.jl) | pixel driven backprojection for equally spaced, parallel rays |
| [`pixels_flexible.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/pixels_flexible.jl) | pixel driven backprojection for all other rays within a slice |
| [`cone.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/cone.jl) | everything for `RadonFlexibleCone`, also its selection of the method and its reference |
| [`reference.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/reference.jl), [`utils.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/utils.jl) | straightforward implementation, see [below](#The-reference-implementation) |
| [`chainrules.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/chainrules.jl), [`ext/`](https://github.com/roflmaostc/RadonKA.jl/tree/main/ext) | automatic differentiation |

*Ray driven* means that one work item follows a ray, and *pixel driven* that one work item handles a pixel and searches the rays which hit it.

## Geometries
The methods don't distinguish between the four geometries for rays within a slice. They use two properties, which are independent of each other:

|  | rays are parallel (`RadonParallel`) | two heights per ray (`RadonFlexible`) |
|:---|:---|:---|
| **`RadonCircle`** | `RadonParallelCircle` | `RadonFlexibleCircle` |
| **`RadonRectangle`** | `RadonParallelRectangle` | `RadonFlexibleRectangle` |

* The kernels get one vector `in_height` and one vector `out_height`. For parallel rays, both are the same.
* The shape is a `CircleRegion` or a `RectangleRegion`. The ray driven methods only need it in the function `_ray`, which calculates where a ray starts and ends. The pixel driven ones treat the pixels at the border of a circle separately.
* `RadonFlexibleCone` is separate, because a ray passes several slices.

## Which method is used?
The thresholds are measured with a RTX 3060 and a Ryzen 5900X. In the tables, `N` is the larger one of the first two sizes of the image, `Nz` the number of slices, 
`n` the number of rays per angle, and `rays = n * length(angles)`.
The first row whose condition is true is used.

Everything which is not the `CPU` backend of KernelAbstractions.jl is treated as a GPU.

### Radon transform
| Backend | Condition | Method |
|:---|:---|:---|
| GPU, `N ≤ 256` | `rays ≥ 64N` | `_radon_packed!` |
| GPU, `N > 256` | `rays ≥ 8N`, or `rays ≥ 24N` for an array `μ` | `_radon_packed!` |
| CPU | `rays ≥ 10N` | `_radon_packed!` |
| all | otherwise | `_radon_direct!` |

`_radon_packed!` copies the image into two buffers first, `_radon_direct!` reads the image itself.

### Backprojection on a GPU
| Condition | Method |
|:---|:---|
| `N < 100` | `_backproject_direct!` |
| `μ` is not an array, the rays are parallel and equally spaced, and there are enough of them (1) | `_backproject_pixels!` |
| `μ` is not an array, `n ≤ 8000`, more than 2 slices (more than 3 with a constant `μ`), and enough rays (1) | `_backproject_pixels_flexible!` (2) |
| `rays ≥ 64N` if `N ≤ 256`. For larger images `rays ≥ 32N`, or `rays ≥ 8N` for a single slice | `_backproject_lockstep!` |
| otherwise | `_backproject_direct!` |

1. *Enough rays* means `n ≥ N ÷ 8` if `N ≤ 256`, and `n ≥ N ÷ 40` for larger images. A single slice also requires `N ≥ 256`. 
   Equally spaced rays need a distance of at least 1/64 pixel.
2. It switches to `_backproject_lockstep!` if too many rays cross each other: there is a cell of the [lookup table](algorithms.md#Arbitrary-rays:-a-lookup-table) with more than 8 groups of rays.

`_backproject_pixels!` and `_backproject_pixels_flexible!` are pixel driven and don't need atomic operations. The other two follow the rays and do.

### Backprojection on a CPU
| Condition | Method |
|:---|:---|
| `Nz > 4`, `N > 150`, `μ` is not an array, and `rays ≥ 4N` (3) | `_backproject_bands!` |
| enough memory (4), and `rays ≥ 12N * n_chunks` | `_backproject_private!` |
| no `μ`, the rays are parallel and equally spaced, and `n ≥ N / 2` | `_backproject_pixels!` |
| enough memory (4), and `rays ≥ 1.5N * n_chunks` | `_backproject_private!` |
| otherwise | `_backproject_direct!` |

3. `rays ≥ (4 + n_threads / 2) * N` if `_backproject_pixels!` is an alternative.
4. `_backproject_private!` needs `n_chunks` copies of the image. This is the number of threads (or of angles, if there are fewer), but all of them need at most 2 GiB. 
   *Enough memory* means that at least half of the copies fit into this limit.

### Cone beams
`radon` always uses `_radon_cone!`. `backproject` uses `_backproject_cone_columns!` if all of these conditions are true, and otherwise `_backproject_cone_rays!`, which needs atomic operations:

* no absorption
* a regular detector: `height` only depends on the first dimension, and `z` is equally spaced along the second one. At most 8000 rays along `height`
* the rays don't cross each other along `z` within the volume, their order is increasing, and their distance is larger than 1/64 pixel
* at most 7 rays cross the boundary between two voxels within one pixel, and the limit (2) for the lookup table

### Ask the package
The selection is a normal function. `backend` can be anything else than a `CPU` to get the method for a GPU:
```julia
julia> using RadonKA

julia> geometry = RadonParallelCircle(512, -255:255);

julia> size_sinogram, size_image, μ = (511, 500, 100), (512, 512, 100), nothing;

julia> RadonKA._backproject_method(:gpu, size_sinogram, size_image, geometry, μ, Float32)
(RadonKA._backproject_pixels!, (-255.0f0, 1.0f0))

julia> RadonKA._backproject_method(RadonKA.KernelAbstractions.CPU(), size_sinogram, size_image, geometry, μ, Float32)
(RadonKA._backproject_bands!, ())
```
The second entry of the tuple are additional arguments, here the first height and the distance between the rays.

## Automatic differentiation
`radon` is linear in the image, and `backproject` is its adjoint. So the pullback of one is a call of the other one, and no package has to differentiate a kernel.

The rules are defined for `_radon`, `_backproject` and `_filter_sinogram`. `backproject_filtered` does not need its own rule, because it calls the last two.
All packages share the functions in [`chainrules.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/chainrules.jl): 
`_adjoint` returns the adjoint operator, `_filter_gradient` the gradient with respect to the filter, and `_check_constant` throws an error for the derivatives which are not implemented.

| Package | How it is supported |
|:---|:---|
| Zygote.jl and others | `rrule` and `frule` of ChainRulesCore.jl |
| Enzyme.jl | extension with `EnzymeRules`, also for `_radon!` and `_backproject!`. It only depends on EnzymeCore.jl |
| Mooncake.jl | extension with `rrule!!` and `frule!!`, also for `_radon!` and `_backproject!` |
| ForwardDiff.jl | extension. The values and all partial derivatives are processed as additional slices of one array. This is not possible for cone beams, where they are separate calls |
| ReverseDiff.jl | extension, which imports the rules of ChainRulesCore.jl |

Derivatives with respect to the angles and `μ` are an error in forward mode. In reverse mode, a rule often doesn't know whether they are needed. Therefore, the extensions for Enzyme.jl and Mooncake.jl 
return `NaN` instead of a wrong zero.

## The reference implementation
[`reference.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/reference.jl) contains the kernels of version 0.6.3. They follow a ray from one intersection with the grid to the next one.
They are much slower, but short and easy to understand. There are two reasons to keep them:

* **Tests:** all optimized methods are compared with `_radon_reference` and `_backproject_reference`.
* **Other element types:** the optimized methods only support `Float32` and `Float64`. For the circles, `radon` with e.g. `BigFloat` uses the reference. 
  `backproject` of `BigFloat` only works for cone beams, because the reference for the circles uses atomic operations.

The rectangles only support `Float32` and `Float64` (also complex). The tests compare them with another independent implementation in 
[`test/oracle.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/test/oracle.jl), which creates the matrix of the operator.
The reference for cone beams is at the end of [`cone.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/cone.jl). It works for all number types.
