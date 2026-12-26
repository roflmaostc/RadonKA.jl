# Benchmark and Comparison with Matlab, Astra, torch-radon
Tested on a AMD Ryzen 9 5900X 12-Core Processor with 24 Threads and a NVIDIA GeForce RTX 3060 with Julia 1.10.0 on Ubuntu 22.04.

# Results

|                               |RadonKA.jl CPU | RadonKA.jl CUDA    | Matlab CPU | Astra CPU | Astra CUDA |torch-radon CUDA|
|-------------------------------|---------------|-------------------|------------|-----------|-----------|----------------|
|2D sample - Radon              |1.1s           |0.07s              |0.39s       |7.0s       |0.025s     |0.011s           | 
|2D sample - Backprojection     |1.4s           |0.50s              |0.37s       |6.4s       |N/A        |0.008s           | 
|3D sample - Radon              |7.4s           |0.28s              |9.01s       |N/A        |1.12s      |0.062s          |
|3D sample - Backprojection     |7.9s           |0.53s              |3.24s       |N/A        |N/A        |0.063s          |

## Specialized implementation `fast=true`
`radon` and `backproject` offer the keyword `fast=true` which evaluates the same operator with a specialized implementation.
Those benchmarks were done with Julia 1.13.5 and CUDA.jl 6.4 on the same hardware, 500 angles and `Float32`.
The columns show the time of the default and the specialized implementation.

| CUDA (RTX 3060)                 | Radon                    | Backprojection            |
|---------------------------------|--------------------------|---------------------------|
|(1920, 1920), parallel           |77ms → 9.5ms (8.1x)       |556ms → 8.3ms (67x)        |
|(1920, 1920), parallel, `μ` const|79ms → 11ms (7.1x)        |553ms → 19ms (28x)         |
|(1920, 1920), parallel, `μ` array|544ms → 65ms (8.4x)       |996ms → 162ms (6.2x)       |
|(1920, 1920), flexible           |51ms → 10ms (5.0x)        |499ms → 54ms (9.3x)        |
|(1920, 1920), flexible, `μ` const|55ms → 12ms (4.5x)        |497ms → 80ms (6.2x)        |
|(512, 512, 100), parallel           |255ms → 28ms (9.2x)    |634ms → 39ms (16x)         |
|(512, 512, 100), parallel, `μ` const|307ms → 32ms (9.6x)    |641ms → 57ms (11x)         |
|(512, 512, 100), parallel, `μ` array|618ms → 84ms (7.4x)    |959ms → 537ms (1.8x)       |
|(512, 512, 100), flexible           |276ms → 30ms (9.3x)    |729ms → 75ms (9.8x)        |
|(512, 512, 100), flexible, `μ` const|333ms → 34ms (9.7x)    |741ms → 85ms (8.7x)        |

| CPU (24 threads)                | Radon                    | Backprojection            |
|---------------------------------|--------------------------|---------------------------|
|(1920, 1920), parallel           |1.16s → 0.20s (5.7x)      |1.47s → 0.23s (6.4x)       |
|(1920, 1920), parallel, `μ` const|1.80s → 1.05s (1.7x)      |2.34s → 1.74s (1.3x)       |
|(1920, 1920), flexible           |1.32s → 0.24s (5.5x)      |1.72s → 0.58s (3.0x)       |
|(512, 512, 100), parallel           |7.85s → 0.40s (20x)    |8.26s → 0.96s (8.6x)       |
|(512, 512, 100), parallel, `μ` const|11.9s → 2.14s (5.5x)   |13.8s → 4.04s (3.4x)       |
|(512, 512, 100), flexible           |8.80s → 0.45s (19x)    |9.33s → 1.35s (6.9x)       |

The backprojection is the fastest for equally spaced rays of `RadonParallelCircle` without an absorption array.
Rays of `RadonFlexibleCircle` and not equidistant rays are also processed without atomic operations if they do not cross each other, i.e. `in_height` and `out_height` are sorted in the same direction.
Crossing rays, absorption arrays and small problems use atomic operations. The same holds for single slices on the CPU because it is faster there.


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

