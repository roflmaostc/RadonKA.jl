# Straightforward implementation: Each ray is traced from one intersection with the grid to the next one.
#
# It works for all number types (e.g. dual numbers or `BigFloat`), hence it is used if the element type is neither 
# `Float32` nor `Float64`. The tests use it as reference for the optimized methods.

_get_μ_array(μ::Nothing) = nothing 
_get_μ_array(μ::Number) = nothing
_get_μ_array(μ::AbstractArray) = μ

function make_absorption_f(μ, ::Type{T}) where T
    @inline (i, j, iz, x, y, x_start, y_start) -> one(T)
end

function make_absorption_f(μ::Number, ::Type{T}) where T
    @inline (i, j, iz, x, y, x_start, y_start) -> exp(-T(μ) * sqrt((x - x_start)^2 + (y - y_start)^2))
end

function _radon_reference(img::AbstractArray{T, 3}, angles_T::AbstractVector,
        geometry::Union{RadonParallelCircle, RadonFlexibleCircle}, μ) where  {T}

    @assert size(img, 1) == size(img, 2) "Arrays has to be quadratically shaped"
    @assert size(img, 1) == geometry.N
    _check_μ_size(μ, size(img)...)
    if geometry isa RadonFlexibleCircle
        @assert size(geometry.in_height, 1) == size(geometry.out_height, 1)
    end
    backend = KernelAbstractions.get_backend(img)
 
    # angles_T might be a normal vector instead of Cuvector. fix it. 
    angles = similar(img, (size(angles_T, 1),))
    angles .= typeof(angles)(angles_T) 
    
    # in_height could be a range or a CPU vector, so convert it to an array
    in_height = similar(img, (size(geometry.in_height, 1),))
    in_height .= typeof(in_height)(geometry.in_height) 
    

    # wieghts could be a range or a CPU vector, so convert it to an array
    weights = similar(img, (size(geometry.in_height, 1),))
    weights .= typeof(weights)(geometry.weights) 

    if geometry isa RadonFlexibleCircle
        out_height = similar(img, (size(geometry.out_height, 1),))
        out_height .= typeof(out_height)(geometry.out_height) 
    else
        out_height = in_height
    end

    # geometry can be very densely sampled, hence the sinogram depends on geometry size
    N_sinogram = length(geometry.in_height)
    # we only propagate inside this in circle
    # convert radius to correct float type, very important for performance!
    radius = T((size(img, 1) - 1) ÷ 2)
    # the midpoint of the array
    # convert to correct type
    mid = T(size(img, 1) ÷ 2 + 1 +  1 // 2)
    N_angles = length(angles)

    # final sinogram
    sinogram = similar(img, (N_sinogram, N_angles, size(img, 3)))
    fill!(sinogram, 0)

    # create an absorption function, maps just to 1 in case isnothing(μ)
    absorb_f = make_absorption_f(μ, T)
    
    μ_array = _get_μ_array(μ)

    args = (sinogram, img, weights, in_height, out_height, angles, mid, radius, absorb_f, μ_array)
    if isbitstype(T)
        # of the kernel goes
        reference_radon_kernel!(backend)(args..., ndrange=size(sinogram))
        KernelAbstractions.synchronize(backend)    
    else
        # `BigFloat` for example is not supported by the kernels of KernelAbstractions 0.10
        Threads.@threads for I in CartesianIndices(sinogram)
            _reference_trace_ray!(Tuple(I), args...)
        end
    end
    return sinogram
end

@inline inside_circ(ii, jj, mid, radius) = (ii - mid)^2 + (jj - mid)^2 ≤ radius ^2 

@kernel function reference_radon_kernel!(sinogram::AbstractArray{T}, @Const(img), 
                                @Const(weights), @Const(in_height), 
                                @Const(out_height), @Const(angles), mid,
                                radius, absorb_f, μ_array) where {T}
    I = @index(Global, NTuple)
    _reference_trace_ray!(I, sinogram, img, weights, in_height, out_height, angles, mid, radius, absorb_f, μ_array)
end

@inline function _reference_trace_ray!((i, iangle, i_z), sinogram::AbstractArray{T}, img, weights, in_height, out_height, 
                                       angles, mid, radius, absorb_f, μ_array) where {T}
    @inbounds sinα, cosα = sincos(angles[iangle])
    @inbounds ybegin = T(in_height[i])
    @inbounds yend = T(out_height[i])


    # weights
    @inbounds weight = weights[i]
    # map the detector positions on a circle
    # also rotate according to the angle
    x_dist_rot, y_dist_rot, x_dist_end_rot, y_dist_end_rot = 
        next_ray_on_circle(ybegin, yend, mid, radius, sinα, cosα)

    # new will be always the current coordinates
    # end the final destination
    # and old is the previous one
    xnew = x_dist_rot
    ynew = y_dist_rot
    xend = x_dist_end_rot
    yend = y_dist_end_rot
    xold, yold = xnew, ynew


    tmp = zero(T)
    ray_intensity = one(T)
    # we store the initial direction of the ray, required to detect if we passed the end point
    xdir, ydir = xend - xnew, yend - ynew
    # we have to stop tracing once we passed the end point
    while !passed_end(xnew, ynew, xend, yend, xdir, ydir)
        # find next intersection point with integer grid
        xnew, ynew, _, _ = next_cell_intersection(xnew, ynew, xend, yend)

        # if we leave the circle, this is the end
        inside_circ(xnew, ynew, mid, radius + T(0.5)) || break
        
        # switch of i and j intentional to keep it consistent with existing code
        icell, jcell = find_cell(xnew, ynew, xold, yold)

        @inbounds value_in = img[icell, jcell, i_z]
        value, ray_intensity = calc_deposit_value(value_in,  weight, sinogram, i, 
                                                  iangle, i_z, icell, jcell, xnew, ynew,
                                                  x_dist_rot, y_dist_rot, absorb_f,
                                                  xold, yold, ray_intensity, μ_array)
        # add value to ray, potentially attenuate by attenuated exp factor
        @inbounds tmp += value 
        xold, yold = xnew, ynew
    end 
    @inbounds sinogram[i, iangle, i_z] = tmp
    return nothing
end

# we have two different cases
# - one μ_array which is nothing in case the absorption is constant, then we use
#   the simple absorption function absorb_f
# - one μ_array which is not nothing, then we use the absorption array
#
# the function returns the value and the new ray_intensity
# so we can reuse the whole code but whether if μ is an array or not, we do 
# two different things
@inline function calc_deposit_value(value_in, weight, sinogram, i, iangle, i_z, icell, jcell, xnew, ynew, x_dist_rot, y_dist_rot, absorb_f, xold, yold, ray_intensity, μ_array::Nothing)
    # calculate intersection distance
    distance = sqrt((xnew - xold)^2 + (ynew - yold) ^2)
    value = weight * distance * value_in * absorb_f(icell, jcell, i_z, xnew, ynew, x_dist_rot, y_dist_rot)
    return value, ray_intensity
end

@inline function calc_deposit_value(value_in, weight, sinogram, i, iangle, i_z, icell, jcell, xnew, ynew, x_dist_rot, y_dist_rot, absorb_f, xold, yold, ray_intensity, μ_array)
    distance = sqrt((xnew - xold)^2 + (ynew - yold) ^2)
    

    @inbounds f = exp(-distance * μ_array[icell, jcell, i_z])
    ray_intensity *= f 
    value = value_in * weight * distance * ray_intensity 
    return value, ray_intensity
end

function _backproject_reference(sinogram::AbstractArray{T, 3}, angles_T::AbstractVector, 
                      geometry::Union{RadonParallelCircle, RadonFlexibleCircle}, μ) where T
    @assert size(sinogram, 2) == length(angles_T) "size of angles does not match sinogram size"
    @assert size(sinogram, 1) == size(geometry.in_height, 1)
    if geometry isa RadonFlexibleCircle
        @assert size(sinogram, 1) == size(geometry.out_height, 1)
    end

    _check_μ_size(μ, geometry.N, geometry.N, size(sinogram, 3))

    backend = KernelAbstractions.get_backend(sinogram)
 
    # angles_T might be a normal vector instead of Cuvector. fix it. 
    angles = similar(sinogram, (size(angles_T, 1),))
    angles .= typeof(angles)(angles_T) 
    
    weights = similar(sinogram, (size(geometry.in_height, 1),))
    weights .= typeof(weights)(geometry.weights) 

    in_height = similar(sinogram, (size(geometry.in_height, 1),))
    in_height .= typeof(in_height)(geometry.in_height) 

    if geometry isa RadonFlexibleCircle
        out_height = similar(sinogram, (size(geometry.out_height, 1),))
        out_height .= typeof(out_height)(geometry.out_height) 
    else
        out_height = in_height
    end

    # geometry can be very densely sampled, hence the sinogram depends on geometry size
    N = geometry.N
    # we only propagate inside this in circle
    # convert radius to correct float type, very important for performance!
    radius = T((N - 1) ÷ 2)
    # the midpoint of the array
    # convert to good type
    mid = T(N ÷ 2 + 1 +  1 // 2)
    N_angles = length(angles)

    img = similar(sinogram, (N, N,  size(sinogram, 3)))
    fill!(img, 0)

    # create an absorption function, maps just to 1 in case isnothing(μ)
    absorb_f = make_absorption_f(μ, T)

    μ_array = _get_μ_array(μ)

    # of the kernel goes
    kernel! = reference_backproject_kernel!(backend)
    kernel!(img, sinogram, weights, in_height, out_height, angles, 
            mid, radius, absorb_f, μ_array,
            ndrange=(size(sinogram, 1), N_angles, size(img, 3)))
    KernelAbstractions.synchronize(backend)    
    return img 
end



@kernel function reference_backproject_kernel!(img::AbstractArray{T}, @Const(sinogram),
        @Const(weights), @Const(in_height), @Const(out_height), @Const(angles), 
        mid, radius, absorb_f, μ_array) where {T}
    i, iangle, i_z = @index(Global, NTuple)
    
    @inbounds sinα, cosα = sincos(angles[iangle])

    @inbounds ybegin = T(in_height[i])
    @inbounds yend = T(out_height[i])
    
     # weights
    @inbounds weight = weights[i]

    # map the detector positions on a circle
    # also rotate according to the angle
    x_dist_rot, y_dist_rot, x_dist_end_rot, y_dist_end_rot = 
        next_ray_on_circle(ybegin, yend, mid, radius, sinα, cosα)
    

    # new will be always the current coordinates
    # end the final destination
    # and old is the previous one
    xnew = x_dist_rot
    ynew = y_dist_rot
    xend = x_dist_end_rot
    yend = y_dist_end_rot
    xold, yold = xnew, ynew



    tmp = zero(T)
    ray_intensity = one(T)
    # we store the initial direction of the ray, required to detect if we passed the end point
    xdir, ydir = xend - xnew, yend - ynew
    # we have to stop tracing once we passed the end point
    while !passed_end(xnew, ynew, xend, yend, xdir, ydir)
        # find next intersection point with integer grid
        xnew, ynew, _, _ = next_cell_intersection(xnew, ynew, xend, yend)

        # if we leave the circle, this is the end
        inside_circ(xnew, ynew, mid, radius + T(0.5)) || break
        
        # switch of i and j intentional to keep it consistent with existing code
        icell, jcell = find_cell(xnew, ynew, xold, yold)


        # there is two different cases.
        # - one μ_array which is nothing in case the absorption is constant, then we use
        #   the simple absorption function absorb_f
        # - one μ_array which is not nothing, then we use the absorption array
        #   and calculate the absorption with the ray_intensity iteratively
        #   based on the previous value of the ray_intensity. Slightly more inaccurate
        #   but the only option if μ is not constant in space
        @inbounds value_in = sinogram[i, iangle, i_z]
        value, ray_intensity = calc_deposit_value(value_in,  weight, sinogram, i, 
                                                  iangle, i_z, icell, jcell, xnew, ynew,
                                                  x_dist_rot, y_dist_rot, absorb_f,
                                                  xold, yold, ray_intensity, μ_array)
        # add value to ray, potentially attenuate by attenuated exp factor
        @inbounds Atomix.@atomic img[icell, jcell, i_z] += value 
        xold, yold = xnew, ynew
    end 
end

const RECTANGLE_ELTYPES = "Rectangular geometries only support arrays with the element types Float32 and Float64 (also as Complex)"
_radon_reference(img, angles, geometry::RadonRectangle, μ) = throw(ArgumentError(RECTANGLE_ELTYPES))
_backproject_reference(sinogram, angles, geometry::RadonRectangle, μ) = throw(ArgumentError(RECTANGLE_ELTYPES))
