# How the kernels work
This page explains the algorithms. The [overview](overview.md) shows which of them is used when, and [What we learned](findings.md) why they look like this.

There is also a [Pluto notebook](https://github.com/roflmaostc/RadonKA.jl/blob/main/examples/5_how_the_kernels_work.jl) to try the ideas interactively.

## The operator
The image consists of pixels with a constant value. The value of a ray is the sum of all pixels, multiplied with the length ``\ell`` of the ray within each pixel, the absorption ``E`` and the weight ``w`` of the ray:

```math
y_r = w_r \sum_p E_{r,p}\, \ell_{r,p}\, x_p \qquad \text{(radon)}, \qquad\qquad 
x_p = \sum_r w_r\, E_{r,p}\, \ell_{r,p}\, y_r \qquad \text{(backproject)}
```

Both use the same coefficients, so they are exact adjoints. All methods calculate these coefficients, but in a different order.

## Following a ray
A simple implementation searches the next intersection with the grid again and again. This needs a lot of branches, and the number of steps is different for each ray.

Instead, a ray is followed in steps of one pixel along its *dominant axis*, the one with the larger change of the coordinate. We call one such step a *slab*. 
The slope ``g`` along the other (*minor*) axis is at most 1, so a ray touches **at most two pixels in each slab**:

![](../assets/dev_ray.svg)

The numbers on the left are the lengths. The length within a full slab is always ``\ell = \sqrt{1 + g^2}``. 
Only the fraction `whi` in the upper pixel is unknown. If the ray covers the interval ``[f, f + |g|]`` along the minor axis, relative to the lower edge of the lower pixel, then

```math
w_\mathrm{hi} = \max\left(0, \frac{f + |g| - 1}{|g|}\right), \qquad w_\mathrm{lo} = 1 - w_\mathrm{hi}
```

This simplified version is already correct for a ray which enters at the left edge of the image, and leaves it at the right one:
```julia
# pixel (k, j) covers k-1..k along the first dimension, and j..j+1 along the second one
function trace(img, q₀, g)
    acc, ℓ = 0.0, sqrt(1 + g^2)
    for k in 0:size(img, 1)-1
        # lower end of the ray within this slab
        lower = q₀ + min(k * g, (k + 1) * g)
        i = floor(Int, lower)
        whi = max(0, (lower - i + abs(g) - 1) / abs(g))
        acc += (1 - whi) * img[k + 1, i] + whi * img[k + 1, i + 1]
    end
    return acc * ℓ
end
```

The real code is split into two parts:
* `_ray` calculates the start, the end and the slope of a ray in closed form. This is the only part which depends on the shape of the image.
* `_march` handles the first and the last slab, which are only partially crossed (`_partial_slab`), and all full slabs in between (`_full_slab`). 
  The loop is unrolled by a factor of 4.

`_march` does not know what happens with the pixels. It gets an operation `op(state, row, i, wlo, whi)`:
`Gather` adds the pixels to a sum (`radon`), `Scatter` adds the value of the ray to the pixels with atomic operations (`backproject`), and `PrivateScatter` does the same without atomic operations.

The position is calculated from the index `k` of the slab, and not from the previous position. Hence, rounding errors don't accumulate.

## Two copies of the image
Neighbouring rays should read neighbouring memory. But an array is only contiguous along the first dimension. The numbers are the position in the memory:

![](../assets/dev_copies.svg)

* In the slab of the blue rays, the pixels are next to each other.
* In the slab of the orange rays, they have a distance of a full column.

Therefore, `_radon_packed!` copies the image into a normal and a transposed buffer. For each angle, `_select` returns the one where the minor axis is contiguous. 
Both buffers have a padding with zeros, so a ray at the edge of the image doesn't need a check.

The copies are only worth it if there are enough rays. Otherwise, `_radon_direct!` reads the image itself.

## Several slices at once
The geometry is the same for all slices of a 3D array. So the kernels calculate the weights once, and apply them to `K` slices. 
An element of the buffers is a `Packed{K, T}`, a tuple of `VecElement`. It contains the same pixel of `K` slices, and is loaded with a single vector instruction.

* `radon` uses `K = 4` on GPUs, and up to 16 on CPUs.
* With a single slice (`K = 1`), each element stores a pixel and the next one, because the kernel needs both.
* The dimension `z` is processed in batches, so the buffers only need the memory of `K` slices.

## Bands
A large image doesn't fit into the caches of a GPU. If each ray was followed from the start to the end, neighbouring work items would load everything again and again.
Instead, all rays pass a band of 256 slabs (`BAND_SIZE`) first, and then continue with the next one:

![](../assets/dev_bands.svg)

* The sum of each ray is stored between two bands (`_load_state`, `_store_state!`). For an array `μ`, the intensity is stored too.
* The bands are counted in the marching direction of the ray (`_marching_index`). So each ray passes them in the correct order, even if the rays of another angle come from the other side.

CPUs use the same idea for the backprojection in [`bands.jl`](https://github.com/roflmaostc/RadonKA.jl/blob/main/src/bands.jl). There, a band has only 64 slabs, and one task is responsible for one band of one buffer. No other task writes to 
these pixels, so neither atomic operations nor a copy of the image for each thread are required. Within a band, blocks of 16 rays and 16 angles are processed together, because they update almost the same pixels.

An array `μ` is not possible in this case, because the intensity at the begin of a band depends on all previous ones. Then each task has its own copy of the image (`_backproject_private!`).

## Backprojection without atomic operations
In the backprojection, several rays add their value to the same pixel. On a GPU this requires atomic operations. 
It is faster to loop over the pixels, and to search the rays which hit a pixel.

### Parallel rays: a trapezoid
The length of a ray within a pixel only depends on the angle and on its distance ``\delta`` to the center of the pixel:

![](../assets/dev_trapezoid.svg)

With ``s = |\sin\theta|`` and ``c = |\cos\theta|`` it is a trapezoid:

```math
\ell(\delta) = \min\left(\frac{1}{s}, \frac{1}{c}, \max\left(0, \frac{(s + c)/2 - |\delta|}{s\,c}\right)\right)
```

If the rays are equally spaced, the index of the closest ray follows directly from the position of the pixel. So `_backproject_pixels!` does the following:
1. `pixels_angles_kernel!` stores all constants of each angle in a table.
2. `pixels_pack_kernel!` multiplies the sinogram with the weights, packs several slices and adds a padding with zeros.
3. `pixels_kernel!` loops over the angles for each pixel. If the distance of the rays is at least 1, at most two of them hit a pixel. For a finer sampling, the number is known in advance (`R`).
4. For the circles, `pixels_border_kernel!` handles the few pixels at the border where rays start or end. They are more expensive, and a separate kernel avoids that all other pixels wait for them.

Details which matter for the performance:
* 256 angles are processed at once (`ANGLES_PIXELS`), so this part of the sinogram fits into the cache.
* 32 neighbouring work items of a GPU execute the same instruction. `_tiled_index` arranges them as a block of `8 × 4` pixels instead of a line of 32. They access fewer cache lines of the sinogram.
* One work item handles two or four pixels to share the constants of the angle.

### Arbitrary rays: a lookup table
For arbitrary rays, there is no simple relation between a pixel and the index of the rays. But seen from the detector, the rays are the same for all angles. 
In the rotated coordinates ``u = c\,x + s\,y`` and ``v = -s\,x + c\,y``, with ``s = \sin\theta`` and ``c = \cos\theta``, each ray is a fixed line ``v(u) = A + B u``.

So `_flexible_lookup` creates one table for all angles. Each cell of the size `1 × 1` stores which rays are close to it. For example, these are parallel rays which are refracted at a glass vial, close to the exit:

![](../assets/dev_lookup.svg)

* If the rays don't cross each other, the rays close to a cell have successive indices. The cell stores the first one and the number of pairs of rays in a single `UInt32`.
* In a caustic there are several groups of successive rays. Each group is stored in another layer of the table. With more than 8 layers, the rays are followed instead.

For each angle, `flexible_pixel_kernel!` rotates the position of the pixel, reads the cell, and calculates the exact length for each candidate (`_flexible_length`). 
This is more expensive than the trapezoid with two rays, but it can be shared by up to 16 slices.

### With atomic operations
If `μ` is an array, the intensity at a pixel depends on everything before. The rays have to be followed, with atomic operations.
They are cheaper if neighbouring rays update neighbouring pixels at the same time. In `_march_lockstep`, all rays of a workgroup pass a slab in the same iteration, and rays which start later wait.

## Absorption
`_attenuate` converts the lengths within both pixels into weights. The intensity is evaluated **where the ray leaves the pixel**:

```math
E_{r,p} = \exp\left(-\int_\mathrm{entrance}^\mathrm{exit\ of\ pixel\ } \mu \,\mathrm{d}t\right)
```

* **Constant `μ`** (`RayAbsorption`): the intensity is known at each position in advance. Within the loop, it is multiplied by the same factor for each full slab. Pixel driven methods calculate it for each pixel and ray.
* **Array `μ`** (`ArrayAbsorption`): the intensity is updated pixel by pixel, so it has to be a part of the state of the ray. `μ` is copied into the same buffers as the image.

The type of the absorption is known by the compiler, so `NoAbsorption` has no cost. 
On CPUs, `_exp` is a version of `exp` without branches, which the compiler can vectorize for several slices.

## Numerical details
Most rays of a parallel geometry are exactly on a line of the grid for the angle 0. In this case, rounding errors decide which pixel is hit, and `Float32` has only 24 bits. The following rules make the result well defined:

* **Rays on a grid line** belong to the pixel with the higher index. If the slope is exactly 0, the position is shifted by a small tolerance (`_tie_tolerance`) and then set to the center of the pixel. 
  For the pixel driven methods, `pixels_angles_kernel!` and `_flexible_length` do the equivalent.
* **Multiples of π/2:** `sin(Float32(π))` is not 0. `_sincos_snapped` replaces values below `4eps(T)` by 0.
* **Start of a ray:** the first slab is calculated from the first grid line with `round` (`_first_slab`). With `floor`, a tiny rounding error could shift the full ray by one pixel.
* **Coordinates** are relative to the center of rotation, so the numbers are small.
* **Points far away:** the start and end points can be far outside of the image, e.g. a point source. They are moved to a distance slightly larger than the image in `Float64`, before anything is converted to `Float32`.

`_nearest` returns the nearest integer and the remainder. It adds ``1.5 \cdot 2^{23}``, which shifts the integer into the last bits of a `Float32`. On GPUs this is cheaper than `floor` and a conversion to an integer.

## Cone beams
A ray of a [`RadonFlexibleCone`](@ref) has a slope along two minor axes, and touches at most three voxels in a slab. 

![](../assets/dev_cone.svg)

### Radon transform
Usually the slope along `z` is small. Then a ray stays in the same slice for several slabs. `_cone_march` calculates how many, and handles all of them with the 2D steps from above. 
Only the slabs where the ray changes the slice need the more expensive function `_cone_slab`.

* Both copies of the volume are in a single buffer. Kernels for SPIR-V (OpenCL, oneAPI) can't select one of two arrays at runtime.
* If `z` is the dominant axis, the normal copy is used with other strides (`_cone_layout`).
* Bands are only used for volumes with more than 5e7 voxels.

### Backprojection for a regular detector
For a regular detector, all rays of a detector column are in one plane which contains the direction of `z`. This has two consequences:

1. Seen along `z`, the rays look like a fan beam. The lookup table from above finds the detector columns which hit a pixel ``(x, y)``, and the interval of the length ``w`` along ``u`` in which they cross it.
2. Within this interval, the height of the ray ``k`` is linear in ``u`` and in ``k``.

So for a complete column of voxels above a pixel, we need the sum of all rays within each voxel. This is a difference of two cumulative sums (right figure). `cone_cumulative_kernel!` stores ``C_k = \sum_{j<k} y_j`` for each detector column. 
The sum below a boundary ``b`` between two voxels is

```math
S_b = C_k + F\, y_k
```

where ``k`` is the ray which crosses the boundary within the interval, and ``F`` the fraction of the interval in which it is below. The voxel between the boundaries ``b`` and ``b + 1`` gets ``w\,(S_{b+1} - S_b)``.

The time does not depend on the number of rays per voxel along `z`. Usually only one ray crosses a boundary within a pixel. If the rays are steep or close to each other, up to 7 of them are considered explicitly (`_rays_below`). 
The cumulative sums use a Kahan summation, because the difference of two large numbers would lose the precision of `Float32`.

On GPUs, one work item handles up to 32 voxels along `z`. CPUs have their own kernel, which loops over the full column with vector instructions (`_add_column_cpu!`).

### Everything else
Arbitrary rays and absorption use `_backproject_cone_rays!`. It follows the rays as `radon` does, but with atomic operations.
