# Benchmark and Comparison with Matlab, Astra, torch-radon
Tested on a AMD Ryzen 9 5900X 12-Core Processor with 24 Threads and a NVIDIA GeForce RTX 3060 on Ubuntu 22.04.
The times of RadonKA.jl were measured with Julia 1.13.5 and CUDA.jl 6.4, the ones of the other packages are older (early 2024).

# Results

|                               |RadonKA.jl CPU | RadonKA.jl CUDA    | Matlab CPU | Astra CPU | Astra CUDA |torch-radon CUDA|
|-------------------------------|---------------|-------------------|------------|-----------|-----------|----------------|
|2D sample - Radon              |0.21s          |0.009s             |0.39s       |7.0s       |0.025s     |0.011s           | 
|2D sample - Backprojection     |0.29s          |0.008s             |0.37s       |6.4s       |N/A        |0.008s           | 
|3D sample - Radon              |0.20s          |0.028s             |9.01s       |N/A        |1.12s      |0.062s          |
|3D sample - Backprojection     |0.69s          |0.039s             |3.24s       |N/A        |N/A        |0.063s          |

## Geometries and absorption
Comparison of version 0.6.3 (left) with the current implementation (right), 500 angles and `Float32`.
Both evaluate the same operator. The rectangular geometries did not exist before.
Reproduce it with `benchmark/benchmark.jl`.

### CUDA (RTX 3060)
**(1920, 1920)**

| Geometry | `μ` | Radon | Backprojection |
|----------|-----|-------|----------------|
| `RadonParallelCircle` | - | 76.5ms → 9.04ms (8.5x) | 558ms → 8.25ms (68x) |
| `RadonParallelCircle` | constant | 79.4ms → 10.3ms (7.7x) | 553ms → 19ms (29x) |
| `RadonParallelCircle` | array | 544ms → 26.5ms (21x) | 998ms → 51.3ms (19x) |
| `RadonFlexibleCircle` | - | 51.1ms → 9.94ms (5.1x) | 499ms → 48.1ms (10x) |
| `RadonFlexibleCircle` | constant | 56.5ms → 11.3ms (5x) | 498ms → 50.5ms (9.9x) |
| `RadonFlexibleCircle` | array | 499ms → 28.5ms (18x) | 942ms → 58.8ms (16x) |
| `RadonFlexibleCircle`, crossing rays | - | 49.4ms → 9.79ms (5x) | 329ms → 61.5ms (5.3x) |
| `RadonFlexibleCircle`, crossing rays | constant | 58.1ms → 12.5ms (4.7x) | 330ms → 63.3ms (5.2x) |
| `RadonFlexibleCircle`, crossing rays | array | 317ms → 29.1ms (11x) | 694ms → 73.9ms (9.4x) |
| `RadonParallelRectangle` | - | 12.2ms | 9.61ms |
| `RadonParallelRectangle` | constant | 14.4ms | 54ms |
| `RadonParallelRectangle` | array | 31.8ms | 62.4ms |
| `RadonFlexibleRectangle` | - | 8.95ms | 54.9ms |
| `RadonFlexibleRectangle` | constant | 12.9ms | 56.9ms |
| `RadonFlexibleRectangle` | array | 30.6ms | 67.5ms |

**(512, 512, 100)**

| Geometry | `μ` | Radon | Backprojection |
|----------|-----|-------|----------------|
| `RadonParallelCircle` | - | 263ms → 27.6ms (9.5x) | 635ms → 38.7ms (16x) |
| `RadonParallelCircle` | constant | 319ms → 30.5ms (10x) | 642ms → 56.6ms (11x) |
| `RadonParallelCircle` | array | 622ms → 87.8ms (7.1x) | 956ms → 308ms (3.1x) |
| `RadonFlexibleCircle` | - | 286ms → 29.7ms (9.6x) | 734ms → 74.6ms (9.8x) |
| `RadonFlexibleCircle` | constant | 348ms → 33ms (11x) | 744ms → 86.1ms (8.6x) |
| `RadonFlexibleCircle` | array | 599ms → 98ms (6.1x) | 1.05s → 368ms (2.9x) |
| `RadonFlexibleCircle`, crossing rays | - | 311ms → 31.8ms (9.8x) | 803ms → 405ms (2x) |
| `RadonFlexibleCircle`, crossing rays | constant | 382ms → 35.4ms (11x) | 815ms → 414ms (2x) |
| `RadonFlexibleCircle`, crossing rays | array | 459ms → 106ms (4.3x) | 1.09s → 478ms (2.3x) |
| `RadonParallelRectangle` | - | 30ms | 34.9ms |
| `RadonParallelRectangle` | constant | 33.7ms | 293ms |
| `RadonParallelRectangle` | array | 108ms | 364ms |
| `RadonFlexibleRectangle` | - | 30.6ms | 72.8ms |
| `RadonFlexibleRectangle` | constant | 34.9ms | 355ms |
| `RadonFlexibleRectangle` | array | 113ms | 426ms |

### CPU (24 threads)
**(1920, 1920)**

| Geometry | `μ` | Radon | Backprojection |
|----------|-----|-------|----------------|
| `RadonParallelCircle` | - | 1.25s → 205ms (6.1x) | 1.57s → 286ms (5.5x) |
| `RadonParallelCircle` | constant | 1.87s → 604ms (3.1x) | 2.37s → 666ms (3.6x) |
| `RadonParallelCircle` | array | 2.05s → 1.67s (1.2x) | 2.58s → 1.34s (1.9x) |
| `RadonFlexibleCircle` | - | 1.41s → 235ms (6x) | 1.77s → 310ms (5.7x) |
| `RadonFlexibleCircle` | constant | 2.09s → 677ms (3.1x) | 2.71s → 748ms (3.6x) |
| `RadonFlexibleCircle` | array | 2.27s → 1.82s (1.2x) | 2.95s → 1.48s (2x) |
| `RadonFlexibleCircle`, crossing rays | - | 1.49s → 244ms (6.1x) | 1.94s → 338ms (5.7x) |
| `RadonFlexibleCircle`, crossing rays | constant | 2.31s → 714ms (3.2x) | 3.06s → 765ms (4x) |
| `RadonFlexibleCircle`, crossing rays | array | 2.41s → 1.94s (1.2x) | 3.21s → 1.66s (1.9x) |
| `RadonParallelRectangle` | - | 268ms | 346ms |
| `RadonParallelRectangle` | constant | 754ms | 806ms |
| `RadonParallelRectangle` | array | 2.39s | 1.66s |
| `RadonFlexibleRectangle` | - | 282ms | 352ms |
| `RadonFlexibleRectangle` | constant | 852ms | 904ms |
| `RadonFlexibleRectangle` | array | 2.53s | 1.88s |

**(512, 512, 100)**

| Geometry | `μ` | Radon | Backprojection |
|----------|-----|-------|----------------|
| `RadonParallelCircle` | - | 8.48s → 204ms (42x) | 8.83s → 691ms (13x) |
| `RadonParallelCircle` | constant | 12.6s → 395ms (32x) | 14.5s → 984ms (15x) |
| `RadonParallelCircle` | array | 13.5s → 5.78s (2.3x) | 14.9s → 6.22s (2.4x) |
| `RadonFlexibleCircle` | - | 9.55s → 198ms (48x) | 9.97s → 663ms (15x) |
| `RadonFlexibleCircle` | constant | 14.2s → 431ms (33x) | 15.8s → 1.02s (16x) |
| `RadonFlexibleCircle` | array | 15.3s → 6.42s (2.4x) | 16.8s → 6.96s (2.4x) |
| `RadonFlexibleCircle`, crossing rays | - | 10.6s → 214ms (50x) | 11.1s → 664ms (17x) |
| `RadonFlexibleCircle`, crossing rays | constant | 15.8s → 417ms (38x) | 17.5s → 1.03s (17x) |
| `RadonFlexibleCircle`, crossing rays | array | 16.9s → 6.96s (2.4x) | 20.9s → 7.67s (2.7x) |
| `RadonParallelRectangle` | - | 244ms | 750ms |
| `RadonParallelRectangle` | constant | 460ms | 1.11s |
| `RadonParallelRectangle` | array | 7.13s | 7.49s |
| `RadonFlexibleRectangle` | - | 219ms | 707ms |
| `RadonFlexibleRectangle` | constant | 519ms | 1.15s |
| `RadonFlexibleRectangle` | array | 7.67s | 8.3s |

RadonKA.jl selects one of several methods, depending on the backend, the geometry, `μ` and the number of rays.
Some rules of thumb for the best performance:
* On a GPU, the backprojection is the fastest if the rays do not cross each other, i.e. `in_height` and `out_height` are sorted in the same 
  direction. Equally spaced parallel rays are even faster. Such rays do not need atomic operations.
* A constant `μ` is much cheaper than an array. In case of the rectangular geometries, the backprojection on a GPU always needs atomic operations if there is absorption.
* Several slices in one 3D array are much faster than a loop over 2D arrays. 
* `Float32` and `Float64` are supported by the optimized methods. Other number types are possible but slower.
* On the CPU, start Julia with several threads. The backprojection allocates one buffer per thread (at most 2 GiB in total).


## RadonKA.jl
```julia
 using IndexFunArrays, ImageShow, Plots, ImageIO, PlutoUI, PlutoTest, TestImages
 using RadonKA
 using CUDA, CUDA.CUDAKernels
 using BenchmarkTools
 
 sample_2D = Float32.(testimage("resolution_test_1920"));
 sample_2D_c = CuArray(sample_2D);
 simshow(sample_2D)
 
 angles = range(0, 2π, 500);
 angles_c = CuArray(angles);
 
 # run those cells multiple times
 sinogram = radon(sample_2D, angles);
 @btime sinogram = radon($sample_2D, $angles);
 simshow(sinogram)
 @btime sample_backproject = backproject($sinogram, $angles);
 
 @btime CUDA.@sync sinogram_c = radon($sample_2D_c, $angles_c);
 sinogram_c = radon(sample_2D_c, angles_c);
 @btime CUDA.@sync sample_backproject_c = backproject($sinogram_c, $angles_c);
 
 
 sample_3D = randn(Float32, (512, 512, 100));
 sample_3D_c = CuArray(sample_3D)
 
 sinogram_3D = radon(sample_3D, angles);
 @btime radon($sample_3D, $angles)
 @btime backproject($sinogram_3D, $angles)
 
 sinogram_3D_c = radon(sample_3D_c, angles_c)
 @btime CUDA.@sync radon($sample_3D_c, $angles_c)
 @btime CUDA.@sync backproject($sinogram_3D_c, $angles_c)
```
![](../assets/radonka_sinogram.png)
![](../assets/radonka_backproject.png)


## torch-radon
```python
import torch
import torch_radon


volume = torch_radon.volumes.Volume2D()
angles = torch.tensor(np.linspace(0, 2*np.pi, 500), dtype=torch.float32, device="cuda")
sample = torch.rand(1,1920, 1920, device="cuda")
radon = torch_radon.ParallelBeam(volume=volume, angles=angles, det_spacing=1.0, det_count=1920)


%%timeit
radon.forward(sample)
torch.cuda.synchronize()

sinogram = radon.forward(sample)

%%timeit
radon.backward(sinogram)
torch.cuda.synchronize()



angles = torch.tensor(np.linspace(0, 2*np.pi, 500), dtype=torch.float32, device="cuda")
sample = torch.rand(100, 512, 512, device="cuda")
radon = torch_radon.ParallelBeam(volume=volume, angles=angles, det_spacing=1.0, det_count=512)


%%timeit
radon.forward(sample)
torch.cuda.synchronize()

sinogram = radon.forward(sample)

%%timeit
radon.backward(sinogram)
torch.cuda.synchronize()
```



## Matlab (R2023a)
```matlab
arr = single(imread("/tmp/sample.jpg")); 
%arr = rand(1920, 1920, "single");
theta = linspace(0, 360, 500);

tic;
R = radon(arr, theta);
toc;
R = R / max(R(:));
imwrite(R, "/tmp/matlab_sinogram.png");

tic; 
iR = backproject(R, theta, "linear", "none");
toc;
iR = iR / max(iR(:));
imwrite(iR, "/tmp/matlab_backproject.png");



x = (rand(100, 512, 512, 'single'));

theta = linspace(0, 360, 500);
y = (zeros(size(x, 1), size(radon(squeeze(x(1, :, :)), theta), 1), size(radon(squeeze(x(1, :, :)), theta), 2), 'single'));
ix = zeros(100, 514, 514, "single");

tic;
for i = 1:size(x, 1)
    y(i, :, :) = radon(squeeze(x(i, :, :)), theta);
end
toc;


tic;
for i = 1:size(y, 1)
    ix(i, :, :) = backproject(squeeze(y(i, :, :)), theta);
end
toc;
```

![](../assets/matlab_sinogram.png)
![](../assets/matlab_backproject.png)

## Astra
Some of the benchmarks did not run properly or were providing non-sense.
Astra's docs are unfortunately slightly confusing...
```python
import numpy as np
import matplotlib.pyplot as plt
import imageio.v3 as iio
import astra

im = np.array(iio.imread('/tmp/sample.png'), dtype=np.float32)

plt.imshow(im)


vol_geom = astra.create_vol_geom(1920, 1920)
angles =  np.linspace(0,2 * np.pi,500)

proj_geom = astra.create_proj_geom('parallel', 1.0, 1920, angles)
proj_id = astra.create_projector('line', proj_geom,vol_geom)


%%time
sinogram_id, sinogram = astra.create_sino(im, proj_id)
np.copy(sinogram);

plt.imshow(sinogram)

proj_geom = astra.create_proj_geom('parallel', 1.0, 1920, angles)
proj_id = astra.create_projector('cuda', proj_geom,vol_geom)

%%time
sinogram_id, sinogram = astra.create_sino(im, proj_id)
np.copy(sinogram);

rec_id = astra.data2d.create("-vol", vol_geom)
cfg = astra.astra_dict('BP')
cfg["ReconstructionDataId"] = rec_id
cfg["ProjectionDataId"] = sinogram_id
cfg["ProjectorId"] = proj_id
# Create the algorithm object from the configuration structure
alg_id = astra.algorithm.create(cfg)
# Run back-projection and get the reconstruction

%%time
astra.algorithm.run(alg_id)
f_rec = astra.data2d.get(rec_id)
#np.copy(f_rec)


im_3D = np.random.rand(100, 512, 512)

vol_geom = astra.create_vol_geom(512, 512, 100)

proj_geom = astra.create_proj_geom('parallel3d', 1.0, 1.0, 512, 512, angles)
#proj_id = astra.create_projector('line', proj_geom,vol_geom)

%%time
proj_id, proj_data = astra.create_sino3d_gpu(im_3D, proj_geom, vol_geom)
np.copy(proj_data)


rec_id = astra.data3d.create('-vol', vol_geom)

# Set up the parameters for a reconstruction algorithm using the CUDA
cfg = astra.astra_dict('BP3D_CUDA')
cfg['ReconstructionDataId'] = rec_id
cfg['ProjectionDataId'] = proj_id


# Create the algorithm object from the configuration structure
alg_id = astra.algorithm.create(cfg)

%time
astra.algorithm.run(alg_id, 1)
rec = astra.data3d.get(rec_id)
np.copy(rec)
```

![](../assets/astra_sinogram.png)
![](../assets/astra_backproject.png)

