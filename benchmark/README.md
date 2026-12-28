# Benchmarks
Comparison of RadonKA.jl with torch-radon, ASTRA, TIGRE, LEAP, Dr.TVAM, scikit-image and SciPy, and timings of all geometries, the in-place versions and gradients.
The published results are in the [documentation](https://roflmaostc.github.io/RadonKA.jl/dev/benchmark).

## Usage
On Linux, from this folder:
```bash
./run.sh setup              # install RadonKA.jl, scikit-image, SciPy and ASTRA
./run.sh setup gpu leap     # optional: torch-radon, TIGRE and LEAP. Requires mamba or conda and about 15 GB of disk space
./run.sh setup tvam         # optional: Dr.TVAM

./run.sh                    # everything with small arrays, about 10 minutes
./run.sh gpu                # only GPU, or only `cpu`
./run.sh gpu full           # the sizes of the documentation
```
With an AMD GPU, only RadonKA.jl is measured, because the other GPU libraries require CUDA.
The output is printed and saved in `results/`. Libraries which are not installed are skipped.
All environments are in `.envs/`, delete this folder to remove them.

Use another version of Julia (at least 1.11) with `JULIA="julia +1.13" ./run.sh`.

## Sizes and memory
| | 2D | 3D | Cone beam | Angles |
|:---|:---|:---|:---|---:|
| default | `(512, 512)` | `(256, 256, 32)` | `(128, 128, 64)` | 200 |
| `full` | `(1920, 1920)` | `(512, 512, 100)` | `(512, 512, 100)` and `(256, 256, 256)` | 500 |

The benchmarks don't overload the computer:
* A size is skipped if it might need more than half of the free RAM or GPU memory. `full` needs up to 4 GB.
* The RAM is limited to 50 % (`MEMORY=8G ./run.sh` for another limit, requires systemd). Julia and PyTorch can use at most 60 % of the GPU memory.
* The processes have a low priority. By default, Julia uses half of the threads, and all of them with `full` (`THREADS=4 ./run.sh` for another number).

`cpu full` takes a long time because ASTRA, scikit-image and SciPy use a single thread.
The small arrays are good to check that everything works, but the differences between the libraries are only representative with `full`.

## Files
| File | Content |
|:---|:---|
| `run.sh` | installs and runs everything |
| `comparison.jl`, `comparison.py` | the same problem with RadonKA.jl and all other libraries: time, error compared to the analytical solution, mismatch of the adjoint |
| `printing.jl`, `printing.py` | tomographic volumetric printing with RadonKA.jl and Dr.TVAM, with and without refraction at a glass vial |
| `geometries.jl` | all geometries and types of absorption, compared to the implementation of version 0.6.3 |
| `features.jl` | in-place versions, gradients, and how busy the memory of the GPU is |
| `comparison.m` | Matlab, has to be started manually |
| `plots.jl` | creates the figures `docs/src/assets/bench_*.svg` from the tables in the documentation |
| `common.jl` | sizes, timing and memory checks for the Julia scripts |
| `environments/` | versions of the Python libraries |

Each script also runs on its own, for example `julia --project=. -t auto comparison.jl cuda full`, or `amdgpu` instead of `cuda` for an AMD GPU.
Add `cone` to `comparison.jl` or `comparison.py` to measure only the cone beams.

The test suite compares the results with ASTRA, scikit-image and SciPy as well, see [`test/references.jl`](../test/references.jl).
