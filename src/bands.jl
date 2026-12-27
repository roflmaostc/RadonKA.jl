# Ray driven backprojection for the CPU.
#
# The image is split into bands and each of them is updated by only one task. Therefore, neither atomic operations nor
# one copy of the image per thread are required. As for all packed methods, there is a transposed copy for the rays with
# the other dominant axis, see `rays.jl`. Hence, a band consists of neighbouring slabs, and a ray crosses it from one side to the other.
#
# An array `μ` is not supported, because the intensity at the begin of a band depends on the previous one.

# number of slabs of a band, and the number of rays which are processed together. Both fit into the L2 cache
const SLABS_PER_BAND = 64
const RAYS_PER_BLOCK = 16

@kernel function bands_rays_kernel!(rays, @Const(in_height), @Const(out_height), @Const(angles), params)
    i, iangle = @index(Global, NTuple)
    @inbounds s, c = _sincos_snapped(angles[iangle])
    @inbounds first_dominant, p, q, σ, g, ℓ, φ, τend = _ray(params.region, in_height[i], out_height[i], s, c, params.tol)
    @inbounds rays[i, iangle] = _pack((p, q, σ, g, ℓ, φ, τend, ifelse(first_dominant, one(p), zero(p))))
end

# A work item is responsible for one band of one of the buffers and K slices
@kernel function bands_scatter_kernel!(buffers, @Const(tasks), @Const(sinogram), @Const(rays), absorption, @Const(weights), 
                                       params, z₀, ::Val{K}) where K
    itask = @index(Global)
    @inbounds band, first_dominant, batch = tasks[itask]
    _scatter_band!(buffers[first_dominant ? 2 : 1], band, first_dominant, batch, sinogram, rays, absorption, weights, 
                   params, z₀ + (batch - 1) * K, Val(K))
end

function _scatter_band!(A::AbstractArray{Packed{K, T}}, band, first_dominant, batch, sinogram, rays, absorption, weights, 
                        params, z₀, ::Val{K}) where {K, T}
    P, n_slabs = size(A, 1) % Int32, (size(A, 2) - 3) % Int32
    offset = ((batch - 1) * size(A, 1) * size(A, 2)) % Int32
    first_slab, last_slab = Int32((band - 1) * SLABS_PER_BAND + 1), min(Int32(band * SLABS_PER_BAND), n_slabs)
    # the image might be smaller in this direction
    first_slab > last_slab && return nothing
    # including the padding, which is never written
    first_column, last_column = ifelse(band == 1, 1, first_slab + 1), ifelse(last_slab == n_slabs, size(A, 2), last_slab + 1)
    fill!(view(A, :, first_column:last_column, batch), _pack(_zeros(Val(K), T)))

    n_rays, n_angles = size(rays)
    for angle₀ in 1:ANGLES_PER_BLOCK:n_angles, i₀ in 1:RAYS_PER_BLOCK:n_rays
        for iangle in angle₀:min(angle₀ + ANGLES_PER_BLOCK - 1, n_angles), i in i₀:min(i₀ + RAYS_PER_BLOCK - 1, n_rays)
            @inbounds p, q, σ, g, ℓ, φ, τend, is_first_dominant = _unpack(rays[i, iangle])
            (is_first_dominant > 0) == first_dominant || continue
            @inbounds w = weights[i] * ℓ
            value = ntuple(k -> w * _get_or_zero(sinogram, i, iangle, z₀ + k), Val(K))
            # the bands are counted in marching direction
            slabs = σ > 0 ? (first_slab, last_slab) : (n_slabs + Int32(1) - last_slab, n_slabs + Int32(1) - first_slab)
            _march(PrivateScatter(StridedBuffer(A, Int32(1), offset), value), nothing, nothing, absorption, P, Int32(1), 
                   slabs, n_slabs, first_dominant, params, p, q, σ, g, ℓ, φ, τend, Val(K))
        end
    end
    return nothing
end

@kernel function bands_merge_kernel!(img, @Const(A), @Const(At), z₀, ::Val{K}) where K
    j, batch = @index(Global, NTuple)
    z = z₀ + (batch - 1) * K
    @inbounds for i in axes(img, 1)
        v = map(+, _unpack(A[i + 1, j + 1, batch]), _unpack(At[j + 1, i + 1, batch]))
        for k in 1:min(K, size(img, 3) - z)
            img[i, j, z + k] = v[k]
        end
    end
end

# As many slices as possible, but the buffers of one batch should not need more than 2 GiB
function _slices_bands(::Type{T}, N₁, N₂, Nz) where T
    K_max = 2^31 ÷ (2 * N₁ * N₂ * sizeof(T))
    return Nz == 1 || K_max < 4 ? Val(1) : Nz ≤ 4 || K_max < 8 ? Val(4) : Nz ≤ 8 || K_max < 16 ? Val(8) : Val(16)
end

function _backproject_bands!(img, sinogram::AbstractArray{T, 3}, angles, weights, geometry, μ::Union{Nothing, Number}, 
                             K=_slices_bands(T, _image_size(geometry)..., size(sinogram, 3))) where T
    backend = KernelAbstractions.get_backend(sinogram)
    (N₁, N₂), Nz = _image_size(geometry), size(sinogram, 3)
    weights, in_height, out_height = _ray_inputs(sinogram, weights, geometry)
    params = _ray_parameters(geometry, T)
    # `_ray` is expensive, and required for each band
    rays = _similar_packed(sinogram, Packed{8, T}, (size(sinogram, 1), size(sinogram, 2)))
    bands_rays_kernel!(backend)(rays, in_height, out_height, angles, params, ndrange=size(rays))

    n_bands, n_batches = cld(max(N₁, N₂), SLABS_PER_BAND), cld(Nz, _value(K))
    # Process several batches of slices at once, because there should be more tasks than threads
    batches = clamp(cld(2 * Threads.nthreads(), n_bands), 1, n_batches)
    buffers = map(sz -> _similar_packed(sinogram, Packed{_value(K), T}, (_packed_size(sz)..., batches)), ((N₁, N₂), (N₂, N₁)))
    for batch₀ in 0:batches:n_batches-1
        n = min(batches, n_batches - batch₀)
        # Some bands require more time than others. Distribute them such that each thread gets different ones
        tasks = [(band, first_dominant, batch) for band in 1:n_bands, first_dominant in (false, true), batch in 1:n]
        tasks = tasks[sortperm([mod(i * 0.618034, 1) for i in eachindex(vec(tasks))])]
        bands_scatter_kernel!(backend, 1)(buffers, tasks, sinogram, rays, _absorption(sinogram, μ), weights, params, 
                                          batch₀ * _value(K), K, ndrange=length(tasks))
        bands_merge_kernel!(backend, 1)(img, buffers..., batch₀ * _value(K), K, ndrange=(N₂, n))
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end
