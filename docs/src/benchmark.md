# Benchmark
All benchmarks were done with an AMD Ryzen 9 5900X (24 threads) and a NVIDIA GeForce RTX 3060 on Ubuntu, with `Float32` and 500 angles.
RadonKA.jl was used with Julia 1.13.5 and CUDA.jl 6.4.

* 2D: image of size `(1920, 1920)`
* 3D: volume of size `(512, 512, 100)`

## Comparison with other libraries
All libraries calculate the same problem: the full quadratic image and as many parallel rays as pixels along one side.
For the fan beam, the source has a distance of `2N` to the center and the detector has `2N` pixels.
The sinograms agree with the analytical solution of a smooth phantom, the relative error of all GPU libraries is about 0.1 %.

### GPU, parallel beam
| | Radon 2D | Backprojection 2D | Radon 3D | Backprojection 3D | Adjoint mismatch 2D |
|:---|---:|---:|---:|---:|---:|
| RadonKA.jl | 11.8 ms | 9.2 ms | **29.4 ms** | **34.9 ms** | < 0.01 % |
| torch-radon 4.0 | **10.8 ms** | **8.8 ms** | 62.2 ms | 63.5 ms | 6.4 % |
| ASTRA 2.6 | 11.0 ms | 11.3 ms | 70.6 ms | 68.5 ms | 6.3 % |
| LEAP 1.26 | 37.2 ms | 28.6 ms | 200.4 ms | 110.4 ms | 0.042 % |
| TIGRE 3.4, Siddon | 27.6 ms | 70.7 ms | 104.4 ms | 69.5 ms | 21 % |
| TIGRE 3.4, interpolated | 74.0 ms | 71.0 ms | 257.6 ms | 70.2 ms | 1.4 % |

### GPU, fan beam
| | Radon 2D | Backprojection 2D | Radon 3D | Backprojection 3D | Adjoint mismatch 2D |
|:---|---:|---:|---:|---:|---:|
| RadonKA.jl | **14.3 ms** | 82.4 ms | **45.1 ms** | 108.0 ms | < 0.01 % |
| torch-radon 4.0 | 14.6 ms | **9.5 ms** | 96.6 ms | **65.6 ms** | 12 % |
| ASTRA 2.6 | 19.3 ms | 119.7 ms | 197.0 ms | 920.6 ms | 12 % |
| LEAP 1.26 | 80.0 ms | 65.7 ms | 451.3 ms | 465.7 ms | < 0.01 % |

The input and the result stay on the GPU, so no transfers are included.
The *adjoint mismatch* is the relative difference between ``\langle A x, A x \rangle`` and ``\langle x, B A x \rangle`` for normally distributed ``x``.
It is 0 if the backprojection ``B`` is the exact adjoint of the Radon transform ``A``, which matters for gradient based optimization.
torch-radon and ASTRA interpolate the sinogram during the backprojection, which is only an approximation of the adjoint.
If this is acceptable, torch-radon is the fastest choice for the backprojection of fan beams, and for all cases if half precision is sufficient (see below).

The fan beam of ASTRA is only available in 2D, so the slices are processed in a loop. TIGRE offers cone beams instead of a stack of fan beams.

### CPU, parallel beam
| | Radon 2D | Backprojection 2D | Radon 3D | Backprojection 3D |
|:---|---:|---:|---:|---:|
| RadonKA.jl, 24 threads | **273.2 ms** | **335.0 ms** | **232.0 ms** | **752.1 ms** |
| RadonKA.jl, 1 thread | 3.04 s | 2.94 s | 1.96 s | 3.37 s |
| ASTRA 2.6, `line` | 6.37 s | 5.91 s | 46.97 s | 43.65 s |
| scikit-image 0.26 | 17.41 s | 10.78 s | 124.47 s | 58.60 s |

### CPU, fan beam
| | Radon 2D | Backprojection 2D | Radon 3D | Backprojection 3D |
|:---|---:|---:|---:|---:|
| RadonKA.jl, 24 threads | **410.3 ms** | **488.6 ms** | **314.3 ms** | **876.1 ms** |
| RadonKA.jl, 1 thread | 4.90 s | 4.81 s | 3.33 s | 5.85 s |
| ASTRA 2.6, `line` | 11.15 s | 10.16 s | 82.30 s | 75.43 s |

ASTRA and scikit-image use a single thread and are called for each slice.

### Half precision
torch-radon can also store the arrays with 16 bit (`Float16`). RadonKA.jl was measured with `Float32`. For the 3D volume:

| | Radon, parallel | Backprojection, parallel | Radon, fan | Backprojection, fan |
|:---|---:|---:|---:|---:|
| RadonKA.jl, `Float32` | 29.4 ms | 34.9 ms | 45.1 ms | 108.0 ms |
| torch-radon 4.0, `Float32` | 62.2 ms | 63.5 ms | 96.6 ms | 65.6 ms |
| torch-radon 4.0, `Float16` | **20.9 ms** | **20.7 ms** | **25.1 ms** | **27.9 ms** |

The additional relative error is only about 0.03 %, but values above 65504 overflow. The arrays have to be scaled, and the number of slices has to be a multiple of 4.

### Reproduce the results
Everything is in the folder [`benchmark`](https://github.com/roflmaostc/RadonKA.jl/tree/main/benchmark). It installs all libraries in separate environments:
```bash
cd benchmark
./run.sh setup julia cpu gpu leap
./run.sh            # small arrays, to try it
./run.sh full       # the arrays of this page
```
For Matlab there is [`comparison.m`](https://github.com/roflmaostc/RadonKA.jl/tree/main/benchmark/comparison.m).
Matlab R2023a (measured in 2024) needs 0.39 s and 0.37 s in 2D, and 9.0 s and 3.2 s in 3D on the same CPU.

## Geometries and absorption
Comparison of the implementation of version 0.6.3 (left) with the current one (right) for the 3D volume. Both evaluate the same operator.
The rectangular geometries did not exist before.
It was created with [`geometries.jl`](https://github.com/roflmaostc/RadonKA.jl/tree/main/benchmark/geometries.jl).

### GPU
| Geometry | `μ` | Radon | Backprojection |
|:---|:---|---:|---:|
| `RadonParallelCircle` | - | 263 ms → 27.6 ms (9.5x) | 635 ms → 38.7 ms (16x) |
| `RadonParallelCircle` | constant | 319 ms → 30.5 ms (10x) | 642 ms → 56.6 ms (11x) |
| `RadonParallelCircle` | array | 622 ms → 87.8 ms (7.1x) | 956 ms → 308 ms (3.1x) |
| `RadonFlexibleCircle` | - | 286 ms → 29.7 ms (9.6x) | 734 ms → 74.6 ms (9.8x) |
| `RadonFlexibleCircle` | constant | 348 ms → 33 ms (11x) | 744 ms → 86.1 ms (8.6x) |
| `RadonFlexibleCircle` | array | 599 ms → 98 ms (6.1x) | 1.05 s → 368 ms (2.9x) |
| `RadonFlexibleCircle`, crossing rays | - | 311 ms → 31.8 ms (9.8x) | 803 ms → 405 ms (2x) |
| `RadonFlexibleCircle`, crossing rays | constant | 382 ms → 35.4 ms (11x) | 815 ms → 414 ms (2x) |
| `RadonFlexibleCircle`, crossing rays | array | 459 ms → 106 ms (4.3x) | 1.09 s → 478 ms (2.3x) |
| `RadonParallelRectangle` | - | 30 ms | 34.9 ms |
| `RadonParallelRectangle` | constant | 33.7 ms | 293 ms |
| `RadonParallelRectangle` | array | 108 ms | 364 ms |
| `RadonFlexibleRectangle` | - | 30.6 ms | 72.8 ms |
| `RadonFlexibleRectangle` | constant | 34.9 ms | 355 ms |
| `RadonFlexibleRectangle` | array | 113 ms | 426 ms |

### CPU
| Geometry | `μ` | Radon | Backprojection |
|:---|:---|---:|---:|
| `RadonParallelCircle` | - | 8.48 s → 204 ms (42x) | 8.83 s → 691 ms (13x) |
| `RadonParallelCircle` | constant | 12.6 s → 395 ms (32x) | 14.5 s → 984 ms (15x) |
| `RadonParallelCircle` | array | 13.5 s → 5.78 s (2.3x) | 14.9 s → 6.22 s (2.4x) |
| `RadonFlexibleCircle` | - | 9.55 s → 198 ms (48x) | 9.97 s → 663 ms (15x) |
| `RadonFlexibleCircle` | constant | 14.2 s → 431 ms (33x) | 15.8 s → 1.02 s (16x) |
| `RadonFlexibleCircle` | array | 15.3 s → 6.42 s (2.4x) | 16.8 s → 6.96 s (2.4x) |
| `RadonFlexibleCircle`, crossing rays | - | 10.6 s → 214 ms (50x) | 11.1 s → 664 ms (17x) |
| `RadonFlexibleCircle`, crossing rays | constant | 15.8 s → 417 ms (38x) | 17.5 s → 1.03 s (17x) |
| `RadonFlexibleCircle`, crossing rays | array | 16.9 s → 6.96 s (2.4x) | 20.9 s → 7.67 s (2.7x) |
| `RadonParallelRectangle` | - | 244 ms | 750 ms |
| `RadonParallelRectangle` | constant | 460 ms | 1.11 s |
| `RadonParallelRectangle` | array | 7.13 s | 7.49 s |
| `RadonFlexibleRectangle` | - | 219 ms | 707 ms |
| `RadonFlexibleRectangle` | constant | 519 ms | 1.15 s |
| `RadonFlexibleRectangle` | array | 7.67 s | 8.3 s |

## What limits the performance?
Measured for the 3D volume on the RTX 3060:
* **Memory bandwidth:** not the limit. The memory of the GPU is only busy for 26 % (`radon`) and 11 % (`backproject`) of the time, almost everything is read from the caches.
  `radon` reaches the power limit of the GPU instead.
* **Memory size:** a volume of size `(512, 512, 512)` and its sinogram with 500 angles need 1 GB. Larger volumes can be processed in parts along `z`, see the [tutorial](tutorial.md).

## Performance tips
RadonKA.jl selects one of several methods, depending on the backend, the geometry, `μ` and the number of rays.
* Use `Float32`, and start Julia with several threads if you use the CPU.
* One 3D array is much faster than a loop over 2D arrays.
* The backprojection on a GPU is the fastest for equally spaced parallel rays, followed by all other rays which do not cross each other,
  i.e. `in_height` and `out_height` are sorted in the same direction.
* A constant `μ` is much faster than an array.
