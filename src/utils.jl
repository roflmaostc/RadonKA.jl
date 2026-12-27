"""
	find_cell(x, y, xnew, ynew)

Find the correct intersected cell.
`a` and `b` are a Vector of length 2

Cells are identified by the coordinates in the lower left
corner of the cell.


|---------------------------|
| 		 |         |        |
|(3,1)   |(3,2)    |(3,3)   |
|--------|---------|--------|
|        |         |        |
|(2,1)   |(2,2)    |(2,3)   |
|--------|---------|--------|
|        |         |        |
|(1,1)   |(1,2)    |(1,3)   |
|--------|---------|--------|
"""
@inline function find_cell(x, y, xnew, ynew)
    x = floor(Int32, (x + xnew) / Int32(2))
    y = floor(Int32, (y + ynew) / Int32(2))
    return x, y
end


@inline function next_cell_intersection(x₀, y₀, x₁, y₁)
    # inspired by 
    #floor_or_ceilx = x₁ ≥ x₀ ? ceil : floor
    #floor_or_ceily = y₁ ≥ y₀ ? ceil : floor
    floor_or_ceilx = (x, x₁, x₀) -> ceil(x - (x₁ < x₀))
    floor_or_ceily = (y, y₁, y₀) -> ceil(y - (y₁ < y₀))

    # https://cs.stackexchange.com/questions/132887/determining-the-intersections-of-a-line-segment-and-grid
    xdiff = x₁ - x₀
    ydiff = y₁ - y₀
    
    txx = (floor_or_ceilx(x₀, x₁, x₀)-x₀)
    #txx = ifelse(txx != 0, txx, txx + sign(xdiff))
    txx = txx + sign(xdiff) * (txx == 0)
    tyy = (floor_or_ceily(y₀, y₁, y₀)-y₀)
    #tyy = ifelse(tyy != 0, tyy, tyy + sign(ydiff))
    tyy = tyy + sign(ydiff) * (tyy == 0)
    
    # if the ray is parallel to an axis it never intersects the grid lines of that axis.
    # Without the check this is 0 / 0 = NaN for rays which are exactly on a grid line
    # and the ray would be lost.
    tx = ifelse(iszero(xdiff), oftype(xdiff, Inf), txx / xdiff)
    ty = ifelse(iszero(ydiff), oftype(ydiff, Inf), tyy / ydiff)
    # decide which t is smaller, and hence the next step
    t = ifelse(tx > ty, ty, tx)
    
    # calculate new coordinates
    x = x₀ + t * (xdiff)
    y = y₀ + t * (ydiff)
    return x, y, sign(xdiff), sign(ydiff)
end


"""
    passed_end(x, y, xend, yend, xdir, ydir)

Check whether the point `(x, y)` on a ray with direction `(xdir, ydir)` reached or passed
the end point `(xend, yend)`.

The projection onto the ray direction is robust. Comparing the signs of `xend - x` and `yend - y`
individually is not: if a ray is almost parallel to an axis, rounding errors
of the minor coordinate flip the sign before the end is reached.
"""
@inline function passed_end(x, y, xend, yend, xdir, ydir)
    return (xend - x) * xdir + (yend - y) * ydir ≤ 0
end


@inline function next_ray_on_circle(y_dist::T, y_dist_end, mid, radius, sinα, cosα) where T 
    x_dist = sqrt(radius^2 - y_dist^2) + T(0.5)
    x_dist_end = -sqrt(radius^2 - y_dist_end^2)
    y_dist_end = y_dist_end
    
    x_dist_rot = mid + cosα * x_dist - sinα * y_dist 
    y_dist_rot = mid + sinα * x_dist + cosα * y_dist
    
    x_dist_end_rot = mid + cosα * x_dist_end - sinα * y_dist_end
    y_dist_end_rot = mid + sinα * x_dist_end + cosα * y_dist_end
    return x_dist_rot, y_dist_rot, x_dist_end_rot, y_dist_end_rot
end
