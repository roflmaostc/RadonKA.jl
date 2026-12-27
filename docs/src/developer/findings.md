# What we learned
For 3D arrays without absorption, version 0.7.0 is about 10 to 20 times faster than 0.6.3 on a GPU, and 40 to 50 times on a CPU. The operator is the same.
This page collects what we found out on the way. Most of it also applies to other GPU kernels in Julia.

The [Overview](overview.md) describes the structure of the package, and [How the kernels work](algorithms.md) the methods which are mentioned here.

!!! note
    All times were measured with a NVIDIA GeForce RTX 3060 and an AMD Ryzen 9 5900X (24 threads), most of them with 500 angles and `Float32`. Many of them are from 
    intermediate versions. They show the effect of a single change, and differ slightly from the final times in the [Benchmark](../benchmark.md).

| Topic | What happened | Effect |
|:---|:---|---:|
| [Algorithm](#What-brought-how-much?) | loop over the pixels instead of atomic operations | 229 ms → 39 ms |
| [Caches](#What-brought-how-much?) | process large images in bands which fit into the cache | 480 ms → 98 ms |
| [Memory fences](#Atomic-operations-are-expensive) | `Atomix.@atomic :monotonic` instead of `Atomix.@atomic` | 359 ms → 204 ms |
| [Inlining](#Small-things-which-matter-in-a-GPU-kernel) | a closure in the inner loop was not inlined | 118 ms → 10 ms |
| [`min` and `max`](#Small-things-which-matter-in-a-GPU-kernel) | use `ifelse` if `NaN` is not possible | 201 ms → 166 ms |
| [`exp` on a CPU](#CPUs-and-KernelAbstractions-0.10) | without branches, so the compiler can vectorize it | 385 ms → 65 ms |
| [Strided memory on a CPU](#CPUs-and-KernelAbstractions-0.10) | a separate kernel with SIMD loops | 21 s → 2.3 s |
| [Plain CUDA.jl](#What-limits-the-performance?) | the same kernel without KernelAbstractions.jl | no difference |


## Why was 0.6.3 slow?
The old kernels are still in `src/reference.jl`. They follow each ray from one intersection with the grid to the next one.
* **Expensive steps:** each step needs divisions, a square root, a test if the ray is still within the circle, and a test if its end is reached.
* **Divergence:** the distance between two intersections is always different. So neighbouring rays, which a GPU processes together, get out of step.
* **Memory:** the image is stored in one orientation only. For half of the angles, neighbouring rays read pixels which are far apart in memory.
* **Atomic operations:** in `backproject`, many rays add their value to the same pixel.


## What brought how much?
![Time after each optimization step](../assets/bench_steps.svg)

The `radon` transform needed a different way to step through the image, and fewer reads from the memory. 

| `radon`, `(512, 512, 100)`, parallel | Time |
|:---|---:|
| 0.6.3 | 255 ms |
| Steps of one pixel, transposed copy of the image (*) | 73 ms |
| Read 4 slices at once (*) | 34 ms |
| Skip the second read if its weight is 0 (*) | 28 ms |
| 0.7.0 | 27 ms |

(*) measured with 96 slices. For a single image of size `(1920, 1920)`, the same steps are 77 ms → 15 ms → 9.5 ms → 7.1 ms. There, each pixel is stored together with
its neighbour, so one read is enough.

`backproject` needed a different algorithm:

| `backproject`, `(512, 512, 100)`, parallel | Time |
|:---|---:|
| 0.6.3 | 634 ms |
| Steps of one pixel, with atomic operations | 229 ms |
| Loop over the pixels, no atomic operations | 39 ms |
| 0.7.0: better order of the pixels, pixels at the border | 31 ms |

| `backproject`, `(512, 512, 100)`, fan beam in a circle | Time |
|:---|---:|
| 0.6.3 | 735 ms |
| Steps of one pixel, with atomic operations | 393 ms |
| Loop over the pixels, a lookup table for the rays | 109 ms |
| 16 instead of 8 slices at once | 75 ms |
| 0.7.0: better order of the pixels, pixels at the border | 56 ms |

Rays which are refracted at a [glass vial](../geometries.md#Refraction-at-a-glass-vial) cross each other. The lookup table first supported only rays which don't cross, 
so this case still used atomic operations. Now an entry can have several groups of rays: 318 ms → 64 ms.

**Large images** did not fit into the cache of the GPU. The rays are now followed in bands of 256 pixels, and all rays of a band are processed before the next one:

| `radon`, all pixels of the image | Before | With bands |
|:---|---:|---:|
| `(512, 512, 32)` | 9.9 ms | 9.2 ms |
| `(1920, 1920, 8)` | 111 ms | 35 ms |
| `(4096, 4096, 4)` | 480 ms | 98 ms |

The time per pixel is now the same for all of these sizes. 


## What limits the performance?
On a GPU, it is the calculation itself and not the memory:
* **Not the bandwidth of the memory:** the memory of the GPU is only busy for 21 % (`radon`) and 10 % (`backproject`) of the time. It is 100 % for a simple `copyto!`.
* **The power:** both functions run at the limit of the GPU (170 W).
* **The number of instructions and the L1 cache:** `radon` calculates about 600 billion ray-pixel intersections per second. The inner loop has 23 instructions for one step and 4 slices.
  In an experiment with an early version, the time decreased from 15 ms to 9 ms with one instead of two reads per step, and to 3.5 ms without any read.
* **Not Julia or KernelAbstractions.jl:** we wrote the `radon` kernel with CUDA.jl only. It needs 9.2 ms, and 9.1 ms with KernelAbstractions.jl. 
* **Memory size:** a volume of size `(512, 512, 512)` and its sinogram need 1 GB. Larger volumes can be processed in parts along `z` (not with cone beams), see the [tutorial](../tutorial.md).

So further improvements most likely require an approximation, for example interpolation or half precision. An exception is `backproject` with an array `μ` on a GPU. 
It still needs atomic operations, and is about 7 times slower than without absorption.


## Atomic operations are expensive
* **Avoid them:** for equally spaced, parallel rays, the length of a ray in a pixel is a simple function of their distance. If each pixel collects its rays, no two threads write to the same pixel. 
  This is 6 times faster (229 ms → 39 ms), and the result is still the exact adjoint.
* **Several slices at once don't help:** reading 4 slices at once is much faster in `radon`. With atomic operations it is the opposite: 229 ms for 1 slice, 280 ms for 4 slices and 450 ms for 8 slices at once.
* **Memory fences:** by default, Atomix.jl guarantees the order of all operations. With KernelAbstractions.jl 0.10 and CUDA.jl 6.6, the compiled kernel contained a `fence.sc.gpu` for each atomic operation.
  Only the sum matters here, so `Atomix.@atomic :monotonic` is sufficient: 359 ms → 204 ms for an array `μ`. With CUDA.jl 6.4 it made no difference (320 ms and 318 ms).
* **Tasks on a CPU:** the image is split into bands, and each task updates only its own bands. The first version had one copy of the image per thread. 695 ms → 300 ms.


## Small things which matter in a GPU kernel
Look at the compiled code with `CUDA.@device_code_ptx` or `CUDA.@device_code_sass` if a kernel is slower than expected.
* **Closures have to be inlined.** A closure within the inner loop became a function call, and its arguments were written to the memory in each step (`st.local` in the PTX code). With `@inline` the 
  time decreased from 118 ms to 10 ms.
* **Captured variables must not change.** If a closure captures a variable which is assigned again, Julia stores it in a box. Such a kernel doesn't compile for a GPU. Use a function with arguments instead.
* **`min` and `max` consider `NaN`.** This needs more instructions than a simple comparison. With `ifelse`, `radon` of a cone beam needs 166 ms instead of 201 ms.
* **`Float64` can sneak in.** `n < last` with a `Float32` and an `Int32` was compiled to a comparison of two `Float64`, which are slow on this GPU. Convert it first: `n < T(last)`.
* **The hardware is faster for `exp`.** Our own exponential function for CPUs (see below) made `radon` with an array `μ` slower on the GPU, 252 ms instead of 93 ms.
* **Reuse what was calculated:** only 3006 pixels of an image with `(512, 512)` pixels are at the border of the circle. Their kernel needed 26 ms of 90 ms because it read the same parameters from the memory again for each of the 16 slices.
* **32 work items execute the same instruction.** For cone beams, a ray needs an additional step where it enters another slice. If 32 consecutive work items are 16 rays of 2 angles (`_cone_index` in `src/cone.jl`), 
  more of them do this at the same time.


## CPUs and KernelAbstractions 0.10
Since version 0.10, KernelAbstractions.jl compiles kernels for the CPU with OpenCL ([POCL](https://portablecl.org)) and SPIR-V. RadonKA.jl supports 0.9 and 0.10. 
Most kernels have about the same speed, but an array `μ` is slower with 0.10. We ran into these problems:
* **Alignment:** the kernels read vectors of up to 64 bytes. The memory of small arrays in Julia is only aligned to 16 bytes, so there was a segmentation fault. `_similar_packed` allocates memory with a sufficient alignment.
* **Selecting an array:** `ifelse(condition, A, B)` for two arrays is an invalid instruction (`OpSelect`) in SPIR-V. `src/cone.jl` stores both copies of the volume in one array and selects the offset.
* **Number types:** kernels only accept bits types. For `BigFloat`, `radon` uses a loop with threads instead.

And for all CPU kernels:
* **What is good for a GPU can be bad for a CPU.** For cone beams, the kernel for GPUs needed 21 s for the backprojection of a `(256, 256, 256)` volume. It writes along `z`, so the memory addresses are far apart and nothing is vectorized. 
  A separate kernel with a SIMD loop along `z` needs 2.3 s.
* **`exp` of Julia has branches**, so a loop over several slices is not vectorized. `_exp` in `src/rays.jl` has none: 385 ms → 65 ms for `radon` with an array `μ` and an image of size `(256, 256, 64)`.


## What did not help
| Idea | Result |
|:---|:---|
| Pure CUDA.jl kernel | same speed |
| `@cuda always_inline=true` | same speed |
| `@cuda fastmath=true` | 8 % faster, but errors of up to 6 % of the maximum |
| Other shapes of the workgroups | less than 10 % difference |
| 8 instead of 4 slices at once in `radon` on a GPU | slower, 33 ms instead of 28 ms |
| Reading with or without `@Const` | same speed |
| Coefficients of each ray and angle in a table | slower |
| Finer lookup table for the rays | same speed |
| Other block sizes in the kernels of torch-radon | `radon` 11 % faster, backprojection the same |


## Precision
* **Rounding errors must not accumulate.** The old kernels calculate each position from the previous one. Now it is calculated from the number of the step. For a backprojection in `Float32` with values up to 283, 
  the mean error decreased from 0.11 to 0.0008.
* **Rays almost parallel to an axis lost their last pixel,** because rounding errors looked like the end of the ray. For the angle `1f-6` and 512 pixels, these were 314 of 511 rays. In `Float64` it happened for the angles π, 3π/2 and 2π.
* **Rays exactly on a grid line** could be lost because of 0 / 0. For an axis this can happen for all rays with half integer positions. Now they always belong to the pixel with the higher index.
* **Pixels at the border:** if a ray ends exactly between two pixels at the border of the circle, rounding decides if it touches one more pixel. So the results of CPU and GPU differ by up to 0.3 %. 
  Within the circle, the error of `Float32` is less than 0.004 %.
* **Absorption:** it is evaluated where the ray leaves the pixel, as in 0.6.3. So the result for a constant `μ` is too small by a factor of about `1 - μ / 2`.


## Exact or approximate backprojection
torch-radon, ASTRA and TIGRE interpolate the sinogram at the center of each pixel. This requires only one interpolated read per pixel and angle, and GPUs have special hardware for it. RadonKA.jl calculates the length of each ray in each pixel.

* **Speed:** the approximation is faster for fan and cone beams, where several rays can hit a pixel and each of them has another direction. For example 66 ms instead of 93 ms for a fan beam, and 80 ms instead of 293 ms for a cone beam.
* **Adjoint:** it is not the adjoint of the Radon transform of these libraries. For random images, the mismatch is 6 % (parallel), 12 % (fan) and more than 30 % (cone) for torch-radon and ASTRA. 
  This matters for optimization, since the gradient is slightly wrong. In RadonKA.jl it is only the rounding error.
* **Smooth images:** exact doesn't mean that a single backprojection is closer to the integral. With one ray per pixel, there is a ripple which depends on the angle. More rays or angles reduce it:

| Angles | Rays per pixel | Error of RadonKA.jl compared to the integral |
|---:|---:|---:|
| 9 | 1 | 4.7 % |
| 90 | 1 | 2.2 % |
| 500 | 1 | 1.0 % |
| 500 | 4 | 0.1 % |
| 500 | 10 | 0.05 % |

SciPy interpolates and has an error of 0.1 % in the first three cases. The image has 65 × 65 pixels.


## Comparison with a ray tracer
[Dr.TVAM](https://github.com/rgl-epfl/drtvam) is a general renderer for [tomographic printing](../benchmark.md#Tomographic-printing). If it was faster, something would be left to optimize. 
But it needs 1829 ms instead of 37 ms for straight rays, and 1360 ms instead of 77 ms for a glass vial. The dose agrees to 0.06 % and 0.26 %, so this was also a good test for the refraction and the absorption.
The price for the speed is the generality: Dr.TVAM also simulates scattering, reflections and other vials.


## Types and compilation
* **Type stability:** [JET.jl](https://github.com/aviatesk/JET.jl) checked 1934 compiled methods. Only a few dynamic dispatches remain, which happen once per call: the choice of the method, and the number of slices as `Val(K)`. 
  There is none within a kernel. `@inferred` in the tests makes sure that the result has a known type.
* **Precompilation:** with KernelAbstractions.jl 0.10, the first `radon` on a CPU takes 0.84 s instead of 2.16 s, and the first `backproject` 0.41 s instead of 1.31 s. 
  Precompiling the package takes 8 s instead of 2 s. For CUDA there is no gain, the first `radon` takes 7.4 s.
* **Tests:** almost all of the time is compilation, so smaller arrays don't help. Enzyme.jl needed 275 s of the 400 s for automatic differentiation, because it compiles again for each combination of types. 
  Fewer combinations of types reduced the time of all tests from 14.5 to 8.9 minutes.


## Pitfalls of tests and benchmarks
* **Uniform random images hide errors.** In one version, some rays visited the bands of an image in the wrong order, so the absorption was wrong. A benchmark with uniform random numbers didn't notice, because they look the same from both sides. 
  The tests did, because they compare each value with an independent implementation.
* **GPU kernels can be tested without a GPU.** `JLArray` of [JLArrays.jl](https://github.com/JuliaGPU/GPUArrays.jl) behaves like an array on a GPU, and fails if a single element is accessed outside of a kernel. The CI uses it.
* **Test on a real GPU too.** Only this showed that single rays were shifted by one pixel in `Float32`.
* **Compare the same thing.** In the old benchmark, ASTRA needed 1.12 s for the 3D volume and RadonKA.jl 0.28 s. But the time of ASTRA included the copy to the GPU and back, and its detector had 512 instead of 100 rows. 
  The result with the data on the GPU and 100 rows is 71 ms, so ASTRA was faster than 0.6.3.
* **Compare the result with an analytical solution,** as in `benchmark/comparison.jl`. A library with a wrong geometry is not slow or fast, it calculates something else.
