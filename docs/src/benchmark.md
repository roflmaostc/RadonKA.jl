# Benchmark
![Time of the Radon transform and the backprojection of a 3D volume with RadonKA.jl, torch-radon, ASTRA, TIGRE and LEAP](assets/bench_gpu.svg)

* **Parallel beams:** RadonKA.jl is about 2 times faster than torch-radon and ASTRA.
* **Fan and cone beams:** the Radon transform is the fastest one, except for a cone beam with a `(256, 256, 256)` volume. There, ASTRA and TIGRE are up to 5 % faster. The backprojection of torch-radon is faster, and for cone beams also the one of ASTRA and TIGRE.
  They are approximations and not the exact adjoint. Among the exact ones, RadonKA.jl is the fastest.
* **Half precision:** torch-radon with `Float16` is faster than RadonKA.jl with `Float32`, see [below](#Half-precision).
* **CPU:** RadonKA.jl is more than 100 times faster than ASTRA, scikit-image and SciPy for 3D volumes. They only use a single thread, but it is also faster with one thread.

Unless noted otherwise, all benchmarks were done with an AMD Ryzen 9 5900X (24 threads) and a NVIDIA GeForce RTX 3060 on Ubuntu, with `Float32` and 500 angles.
RadonKA.jl was used with Julia 1.13.5 and CUDA.jl 6.6. The 2D image has the size `(1920, 1920)` and the 3D volume the size `(512, 512, 100)`.


## Performance tips
RadonKA.jl selects one of several methods, depending on the backend, the geometry, `μ` and the number of rays.
* Use `Float32`, and start Julia with several threads if you use the CPU.
* One 3D array is much faster than a loop over 2D arrays.
* Specify equally spaced rays if possible. The backprojection on a GPU is about twice as fast as for other rays.
* The same applies to the detector of `RadonFlexibleCone`: `z` should be an equally spaced row vector, and the height a vector.
* A constant `μ` is much faster than an array, especially for `backproject` on a GPU.
* The first call on a GPU compiles the kernels, which takes a few seconds.


## Comparison with other libraries
All libraries calculate the same problem: the full quadratic image and as many parallel rays as pixels along one side.
The sinograms agree with the analytical solution of a smooth phantom, the relative error of all GPU libraries is about 0.1 %.
The input and the result stay on the GPU, so no transfers are included.

The *adjoint mismatch* is the relative difference between ``\langle A x, A x \rangle`` and ``\langle x, B A x \rangle`` for normally distributed ``x``.
It is 0 if the backprojection ``B`` is the exact adjoint of the Radon transform ``A``, which matters for gradient based optimization.
torch-radon and ASTRA interpolate the sinogram during the backprojection, which is only an approximation of the adjoint.

### GPU, parallel beam
| | Radon 2D | Backprojection 2D | Radon 3D | Backprojection 3D | Adjoint mismatch 2D |
|:---|---:|---:|---:|---:|---:|
| RadonKA.jl | **7.9 ms** | **8.6 ms** | **28.6 ms** | **33.5 ms** | < 0.01 % |
| torch-radon 4.0 | 10.8 ms | 8.9 ms | 62.2 ms | 63.2 ms | 6.4 % |
| ASTRA 2.6 | 11.0 ms | 11.4 ms | 70.7 ms | 68.5 ms | 6.3 % |
| LEAP 1.26 | 37.2 ms | 28.6 ms | 200.3 ms | 110.3 ms | 0.042 % |
| TIGRE 3.4, Siddon | 27.6 ms | 71.0 ms | 103.8 ms | 69.6 ms | 21 % |
| TIGRE 3.4, interpolated | 74.0 ms | 71.5 ms | 256.8 ms | 69.8 ms | 1.4 % |

### GPU, fan beam
| | Radon 2D | Backprojection 2D | Radon 3D | Backprojection 3D | Adjoint mismatch 2D |
|:---|---:|---:|---:|---:|---:|
| RadonKA.jl | **12.5 ms** | 49.0 ms | **46.9 ms** | 92.7 ms | < 0.01 % |
| torch-radon 4.0 | 14.6 ms | **9.6 ms** | 96.6 ms | **65.6 ms** | 12 % |
| ASTRA 2.6 | 19.2 ms | 119.7 ms | 201.2 ms | 922.7 ms | 12 % |
| LEAP 1.26 | 79.8 ms | 65.6 ms | 449.4 ms | 462.8 ms | < 0.01 % |

The source has a distance of `2N` to the center and the detector has `2N` pixels.
The fan beam of ASTRA is only available in 2D, so the slices are processed in a loop. TIGRE offers cone beams instead of a stack of fan beams.

If an approximate adjoint is acceptable, torch-radon is the fastest choice for the backprojection of fan beams.

### GPU, cone beam
A point source with the distance `2N` to the center, and a flat detector with the distance `N` and `(2N, 2Nz)` pixels.
It is specified with [`RadonFlexibleCone`](@ref).

| | Radon `(512, 512, 100)` | Backprojection | Radon `(256, 256, 256)` | Backprojection | Adjoint mismatch |
|:---|---:|---:|---:|---:|---:|
| RadonKA.jl | **166.1 ms** | 292.6 ms | 177.4 ms | 172.8 ms | < 0.01 % |
| torch-radon 4.0 | 302.0 ms | 81.3 ms | 211.4 ms | 55.5 ms | 34 % |
| ASTRA 2.6 | 262.1 ms | **80.2 ms** | **168.4 ms** | **54.7 ms** | 32 % |
| TIGRE 3.4, Siddon | 245.7 ms | 91.2 ms | 171.7 ms | 59.8 ms | 2.1 % |
| TIGRE 3.4, interpolated | 760.1 ms | 92.1 ms | 502.4 ms | 59.7 ms | 40 % |
| LEAP 1.26 | 1.42 s | 654.9 ms | 868.1 ms | 466.5 ms | 0.026 % |

The mismatch belongs to the larger volume. The backprojections of torch-radon, ASTRA and TIGRE are 3 times faster because they interpolate the detector 
at the center of each voxel, which is not the adjoint. RadonKA.jl calculates the exact intersection of each ray with each voxel, and only LEAP has a similarly small mismatch.

In contrast to the parallel and the fan beam, the phantom only has structures with a width of a few voxels. There, the interpolation of torch-radon and ASTRA is closer to the analytical 
solution (error 0.2 %) than cubic voxels (RadonKA.jl and TIGRE with Siddon, 2.1 %).

RadonKA.jl needs 0.28 s and 1.6 s with a constant absorption `μ`, and 1.7 s for the backprojection of arbitrary rays (volume of size `(512, 512, 100)`). 
On the CPU, `radon` takes 4.7 s and `backproject` 4.4 s.

### Half precision
torch-radon can also store the arrays with 16 bit (`Float16`). RadonKA.jl was measured with `Float32`. For the 3D volume:

| | Radon, parallel | Backprojection, parallel | Radon, fan | Backprojection, fan |
|:---|---:|---:|---:|---:|
| RadonKA.jl, `Float32` | 28.6 ms | 33.5 ms | 46.9 ms | 92.7 ms |
| torch-radon 4.0, `Float32` | 62.2 ms | 63.2 ms | 96.6 ms | 65.6 ms |
| torch-radon 4.0, `Float16` | **21.1 ms** | **20.9 ms** | **26.2 ms** | **28.4 ms** |

The additional relative error is only about 0.03 %, but values above 65504 overflow. The arrays have to be scaled, and the number of slices has to be a multiple of 4.

### AMD GPU
RadonKA.jl also runs on AMD GPUs with [AMDGPU.jl](https://github.com/JuliaGPU/AMDGPU.jl), the other GPU libraries of this page require CUDA.
The arrays and geometries are the ones from above:

| | Array | Radon, RTX 3060 | Radon, RX 7900 XT | Backprojection, RTX 3060 | Backprojection, RX 7900 XT |
|:---|:---|---:|---:|---:|---:|
| Parallel beam | `(1920, 1920)` | 7.9 ms | 2.9 ms | 8.6 ms | 3.1 ms |
| Parallel beam | `(512, 512, 100)` | 28.6 ms | 13.8 ms | 33.5 ms | 10.8 ms |
| Fan beam | `(1920, 1920)` | 12.5 ms | 4.8 ms | 49.0 ms | 19.6 ms |
| Fan beam | `(512, 512, 100)` | 46.9 ms | 21.4 ms | 92.7 ms | 31.9 ms |
| Cone beam | `(512, 512, 100)` | 166.1 ms | 69.9 ms | 292.6 ms | 161.1 ms |
| Cone beam | `(256, 256, 256)` | 177.4 ms | 84.5 ms | 172.8 ms | 111.8 ms |

The adjoint mismatch is < 0.01 % for all of them. The AMD Radeon RX 7900 XT was used with an AMD Ryzen 9 9900X, Julia 1.13.3 and AMDGPU.jl 2.13 on openSUSE,
and it was also connected to the display.

### CPU, parallel beam
| | Radon 2D | Backprojection 2D | Radon 3D | Backprojection 3D |
|:---|---:|---:|---:|---:|
| RadonKA.jl, 24 threads | **244.4 ms** | **390.9 ms** | **212.7 ms** | **306.1 ms** |
| RadonKA.jl, 1 thread | 3.20 s | 3.06 s | 2.10 s | 2.84 s |
| ASTRA 2.5, `line` | 6.60 s | 6.12 s | 47.47 s | 44.13 s |
| scikit-image 0.25 | 17.85 s | 11.36 s | 126.69 s | 62.67 s |
| SciPy 1.15 | 45.50 s | 45.29 s | 326.16 s | 322.46 s |

### CPU, fan beam
| | Radon 2D | Backprojection 2D | Radon 3D | Backprojection 3D |
|:---|---:|---:|---:|---:|
| RadonKA.jl, 24 threads | **412.1 ms** | **553.5 ms** | **338.7 ms** | **474.3 ms** |
| RadonKA.jl, 1 thread | 5.25 s | 5.04 s | 3.56 s | 5.29 s |
| ASTRA 2.5, `line` | 11.27 s | 10.25 s | 83.09 s | 76.10 s |

ASTRA, scikit-image and SciPy use a single thread and are called for each slice. SciPy rotates the image with `scipy.ndimage.rotate`.

Matlab R2023a (measured in 2024) needs 0.39 s and 0.37 s in 2D, and 9.0 s and 3.2 s in 3D on the same CPU.


## Geometries and absorption
Comparison of the implementation of version 0.6.3 (left) with the current one (right) for the 3D volume. Both evaluate the same operator, so the speed-up is only due to the [implementation](developer/findings.md).
The rectangular geometries did not exist before. *Vial* are parallel rays which are refracted at a [glass vial](geometries.md#Refraction-at-a-glass-vial), so they cross each other.

### GPU
| Geometry | `μ` | Radon | Backprojection |
|:---|:---|---:|---:|
| `RadonParallelCircle` | - | 270.6 ms → 27.0 ms (10x) | 628.9 ms → 30.6 ms (21x) |
| `RadonParallelCircle` | constant | 331.3 ms → 30.7 ms (11x) | 643.2 ms → 37.3 ms (17x) |
| `RadonParallelCircle` | array | 557.9 ms → 94.6 ms (5.9x) | 962.8 ms → 206.8 ms (4.7x) |
| `RadonFlexibleCircle` | - | 292.7 ms → 29.2 ms (10x) | 730.1 ms → 56.5 ms (13x) |
| `RadonFlexibleCircle` | constant | 361.0 ms → 33.6 ms (11x) | 743.5 ms → 68.4 ms (11x) |
| `RadonFlexibleCircle` | array | 538.1 ms → 104.1 ms (5.2x) | 1.06 s → 258.8 ms (4.1x) |
| `RadonFlexibleCircle`, vial | - | 302.2 ms → 30.4 ms (9.9x) | 769.2 ms → 64.2 ms (12x) |
| `RadonFlexibleCircle`, vial | constant | 370.7 ms → 35.2 ms (11x) | 780.6 ms → 78.3 ms (10x) |
| `RadonFlexibleCircle`, vial | array | 466.9 ms → 108.5 ms (4.3x) | 1.08 s → 295.5 ms (3.7x) |
| `RadonParallelRectangle` | - | 28.9 ms | 34.3 ms |
| `RadonParallelRectangle` | constant | 33.7 ms | 42.3 ms |
| `RadonParallelRectangle` | array | 107.6 ms | 233.2 ms |
| `RadonFlexibleRectangle` | - | 30.8 ms | 62.7 ms |
| `RadonFlexibleRectangle` | constant | 36.3 ms | 74.8 ms |
| `RadonFlexibleRectangle` | array | 115.7 ms | 295.0 ms |

### AMD GPU
The same with an AMD Radeon RX 7900 XT:

| Geometry | `μ` | Radon | Backprojection |
|:---|:---|---:|---:|
| `RadonParallelCircle` | - | 153.1 ms → 12.6 ms (12x) | 424.7 ms → 10.2 ms (42x) |
| `RadonParallelCircle` | constant | 179.2 ms → 15.8 ms (11x) | 432.2 ms → 13.7 ms (31x) |
| `RadonParallelCircle` | array | 320.5 ms → 43.1 ms (7.4x) | 626.4 ms → 94.7 ms (6.6x) |
| `RadonFlexibleCircle` | - | 159.1 ms → 14.2 ms (11x) | 473.3 ms → 21.8 ms (22x) |
| `RadonFlexibleCircle` | constant | 193.0 ms → 17.7 ms (11x) | 482.5 ms → 29.3 ms (16x) |
| `RadonFlexibleCircle` | array | 333.5 ms → 48.0 ms (6.9x) | 690.3 ms → 112.5 ms (6.1x) |
| `RadonFlexibleCircle`, vial | - | 161.1 ms → 14.9 ms (11x) | 477.8 ms → 25.4 ms (19x) |
| `RadonFlexibleCircle`, vial | constant | 198.1 ms → 18.7 ms (11x) | 489.6 ms → 34.2 ms (14x) |
| `RadonFlexibleCircle`, vial | array | 311.1 ms → 50.8 ms (6.1x) | 687.6 ms → 133.4 ms (5.2x) |
| `RadonParallelRectangle` | - | 14.1 ms | 10.9 ms |
| `RadonParallelRectangle` | constant | 17.7 ms | 17.6 ms |
| `RadonParallelRectangle` | array | 49.2 ms | 106.9 ms |
| `RadonFlexibleRectangle` | - | 15.9 ms | 22.5 ms |
| `RadonFlexibleRectangle` | constant | 19.6 ms | 33.1 ms |
| `RadonFlexibleRectangle` | array | 54.1 ms | 127.9 ms |

### CPU
| Geometry | `μ` | Radon | Backprojection |
|:---|:---|---:|---:|
| `RadonParallelCircle` | - | 9.16 s → 189.0 ms (48x) | 11.33 s → 268.3 ms (42x) |
| `RadonParallelCircle` | constant | 12.90 s → 420.0 ms (31x) | 14.13 s → 531.7 ms (27x) |
| `RadonParallelCircle` | array | 13.60 s → 1.76 s (7.7x) | 13.29 s → 2.54 s (5.2x) |
| `RadonFlexibleCircle` | - | 10.38 s → 206.0 ms (50x) | 11.73 s → 294.9 ms (40x) |
| `RadonFlexibleCircle` | constant | 14.71 s → 467.5 ms (31x) | 16.03 s → 605.1 ms (26x) |
| `RadonFlexibleCircle` | array | 15.41 s → 1.94 s (8x) | 14.89 s → 2.82 s (5.3x) |
| `RadonFlexibleCircle`, vial | - | 10.80 s → 200.6 ms (54x) | 12.20 s → 291.3 ms (42x) |
| `RadonFlexibleCircle`, vial | constant | 15.36 s → 486.7 ms (32x) | 16.77 s → 611.4 ms (27x) |
| `RadonFlexibleCircle`, vial | array | 15.13 s → 1.95 s (7.8x) | 15.47 s → 2.89 s (5.4x) |
| `RadonParallelRectangle` | - | 223.6 ms | 299.4 ms |
| `RadonParallelRectangle` | constant | 502.7 ms | 610.8 ms |
| `RadonParallelRectangle` | array | 2.13 s | 2.96 s |
| `RadonFlexibleRectangle` | - | 231.1 ms | 309.0 ms |
| `RadonFlexibleRectangle` | constant | 528.8 ms | 640.0 ms |
| `RadonFlexibleRectangle` | array | 2.24 s | 3.30 s |


## Tomographic printing
Comparison with [Dr.TVAM](https://github.com/rgl-epfl/drtvam) 0.9, a differentiable renderer for tomographic volumetric printing.
Printing is the backprojection of patterns with absorption, and its adjoint is required for the optimization of the patterns.
The volume has the size `(511, 511, 100)` and there are 500 angles, one ray per pixel of the projector.
The dose of both programs differs by 0.06 % (index matched) and 0.26 % (vial).

| | Print, index matched | Print, vial | Adjoint, index matched | Adjoint, vial |
|:---|---:|---:|---:|---:|
| RadonKA.jl | **37.3 ms** | **77.3 ms** | **31.1 ms** | **35.0 ms** |
| Dr.TVAM 0.9, 1 sample per pixel | 1829 ms | 1360 ms | 149 ms | 182 ms |
| Dr.TVAM 0.9, 4 samples per pixel | 2801 ms | 3401 ms | 564 ms | 724 ms |

Dr.TVAM can also simulate scattering, reflections and vials with other shapes, which is not possible with RadonKA.jl.
See [Refraction at a glass vial](geometries.md#Refraction-at-a-glass-vial) for the geometry.

On an AMD Radeon RX 7900 XT, RadonKA.jl needs 14.2 ms (index matched) and 32.8 ms (vial) for the print, and 14.9 ms and 17.2 ms for the adjoint.


## What limits the performance?
On a GPU, the number of instructions and the power, not the memory and not Julia. See [What we learned](developer/findings.md#What-limits-the-performance?) for the measurements, 
and for everything else we found out during the optimization.


## Reproduce the results
Everything is in the folder [`benchmark`](https://github.com/roflmaostc/RadonKA.jl/tree/main/benchmark). It installs all libraries in separate environments:
```bash
cd benchmark
./run.sh setup julia cpu gpu leap tvam
./run.sh            # small arrays, to try it
./run.sh full       # the arrays of this page
```
The comparison of the geometries was created with [`geometries.jl`](https://github.com/roflmaostc/RadonKA.jl/tree/main/benchmark/geometries.jl), and 
for Matlab there is [`comparison.m`](https://github.com/roflmaostc/RadonKA.jl/tree/main/benchmark/comparison.m).
[`plots.jl`](https://github.com/roflmaostc/RadonKA.jl/tree/main/benchmark/plots.jl) creates the figures from the tables of this documentation.
