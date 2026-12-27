# Contributing
Bug reports, questions and pull requests are welcome on [GitHub](https://github.com/roflmaostc/RadonKA.jl).

## Set up
```bash
git clone https://github.com/roflmaostc/RadonKA.jl
cd RadonKA.jl
julia --project=. -t auto
```
```julia
julia> using Pkg; Pkg.instantiate()

julia> using Revise, RadonKA
```
[Revise.jl](https://github.com/timholy/Revise.jl) has to be installed in your default environment. It also updates the kernels after a change.

## Tests
```julia
julia> Pkg.test(julia_args=["-tauto"])
```
This takes about 7-9 minutes, mostly for the compilation. With [TestEnv.jl](https://github.com/JuliaTesting/TestEnv.jl) in your default environment, you can run a single file:
```julia
julia> using TestEnv; TestEnv.activate()

julia> using RadonKA, Test, FiniteDifferences, ChainRulesTestUtils, Zygote, JLArrays

julia> include("test/cone.jl")
```
`test/rectangles.jl` uses functions from `test/methods.jl`, so include this one first.

| File | Content |
|:---|:---|
| `runtests.jl` | small examples of the API, absorption, complex numbers, filtered backprojection, gradients of the circles |
| `inplace.jl` | `radon!` and `backproject!`, also with views and wrong sizes |
| `methods.jl` | each internal method compared with the reference, rays on grid lines, accuracy of `Float32`, type stability |
| `rectangles.jl`, `oracle.jl` | rectangular geometries, compared with the explicit matrix of the operator |
| `cone.jl` | cone beams and arbitrary rays in 3D, compared with the reference and with analytical solutions |
| `analytical.jl` | rectangles, a disk, Gaussians, absorption, custom rays and a vial, compared with exact integrals |
| `references.jl` | stored results of ASTRA, scikit-image and SciPy. `references.py` creates them |
| `gpu.jl` | all geometries with GPU arrays, compared with the CPU |
| `autodiff.jl` | all packages for automatic differentiation |
| `performance.jl` | the optimized methods have to be faster than the reference |

### On a GPU
CI has no GPU. `test/gpu.jl` uses `JLArray` from JLArrays.jl, which behaves like an array on a GPU. So the methods for GPUs are tested on every computer with Julia 1.11 or newer.

To test CUDA too, add it to the temporary environment of TestEnv.jl:
```julia
julia> using TestEnv; TestEnv.activate()

julia> using Pkg; Pkg.add("CUDA")

julia> ENV["RADONKA_TEST_CUDA"] = "true"

julia> using RadonKA, Test, JLArrays

julia> include("test/gpu.jl")
```
Please do this if you change a kernel.

## Add a geometry
**The rays stay within a slice, and the image is a circle or a rectangle.** Then the kernels don't need a change:
1. Add a `struct` to `src/geometry.jl` with the fields `in_height`, `weights` and `N` or `size` and `center`. Add `out_height` if the rays are not parallel. Write a docstring and export it.
2. Add it to the unions at the end of the file: `RadonCircle` or `RadonRectangle`, and `RadonParallel` or `RadonFlexible`. Also define `_image_size`.
3. If the heights are not given at the border of the circle or as for `RadonFlexibleRectangle`, define `_sorted_heights` in `src/rays.jl`. It returns the heights where the rays enter and leave the region.

**The image has another shape.** Define a new region with methods for `_region`, `_ray` (start and end of a ray) and `_ray_limits`. The pixel driven methods also use `_border_pixels`, `_image_edges` and `_center`.

**The rays pass several slices, or something else is different.** Define `_radon!` and `_backproject!` for the new type, as at the end of `src/cone.jl`. Also define `_volume_size` and `_sinogram_size`.

Then add
* tests: the adjoint (`dot(radon(x), y) ≈ dot(x, backproject(y))`), an independent implementation or an analytical solution, and `test/gpu.jl`
* the docstring to `docs/src/functions.md`, and an example to `docs/src/geometries.md`
* the geometry to `benchmark/geometries.jl`

The rules for automatic differentiation work for all geometries.

## Add a backend
All kernels are written with KernelAbstractions.jl, so in principle a new backend only needs its array type. Only the CPU and CUDA are tested.

* Add the array type to `array_types` in `test/gpu.jl`, and run this file.
* All GPUs use the same methods. `_workgroupsize` in `src/rays.jl` has larger workgroups for CUDA and AMDGPU, because other backends might have lower limits.
* The thresholds for the [selection of the method](overview.md#Which-method-is-used?) are measured with CUDA. They might be different for other GPUs.

## Add a package for automatic differentiation
Packages which use the rules of ChainRulesCore.jl work without a change. For all others, see the files in [`ext/`](https://github.com/roflmaostc/RadonKA.jl/tree/main/ext):
1. Add the package to `[weakdeps]`, `[extensions]`, `[compat]`, and to the tests in `Project.toml`.
2. Define rules for `_radon`, `_backproject` and `_filter_sinogram`. If the package supports mutation, also for `_radon!` and `_backproject!`. The derivative of `_ramp_filter` is zero.
3. Use `_adjoint`, `_filter_gradient` and `_check_constant`. Derivatives with respect to the angles and `μ` should be an error or `NaN`, but never a wrong zero.
4. Add the backend of DifferentiationInterface.jl to `REVERSE_BACKENDS` or `FORWARD_BACKENDS` in `test/autodiff.jl`.

## Benchmarks
The folder [`benchmark`](https://github.com/roflmaostc/RadonKA.jl/tree/main/benchmark) installs and runs everything, also the other libraries:
```bash
cd benchmark
./run.sh setup       # only the first time
./run.sh             # small arrays
./run.sh gpu full    # the arrays of the documentation
```
For a change of the code, `geometries.jl` is the most useful script. It compares all geometries and types of absorption with the reference implementation:
```bash
cd benchmark
julia --project=. -t auto geometries.jl cuda full
```
The results of the documentation are in [Benchmark](../benchmark.md).

If you change a threshold of the selection, measure the methods directly, for example `RadonKA._backproject_lockstep!` against `RadonKA._backproject_direct!`. 
Call each of them once before, and use `CUDA.@sync` on a GPU.

## Documentation
```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate(); include("docs/make.jl")'
cd docs/build
python3 -m http.server --bind localhost
```
The figures of this developer guide are created by [`docs/figures/developer.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/docs/figures/developer.jl), which doesn't need any package:
```bash
julia docs/figures/developer.jl
```
The examples are [Pluto](https://plutojl.org/) notebooks in the folder `examples`, see [Notebooks](../notebooks.md).
Please run a notebook with Pluto after a change, and don't edit the order of the cells by hand.
