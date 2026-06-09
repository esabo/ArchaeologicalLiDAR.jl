module DataIO

export read_laz, read_laz_classified

using LazIO
using PointClouds

"""
    read_laz(filepath::String) -> PointCloud

Opens a LAZ/LAS file, extracts the correctly scaled X, Y, and Z real-world 
coordinates, and returns a compiled PointCloud object. 

Memory is pre-allocated for maximum performance on multi-million point files.
"""
function read_laz(filepath::String)
    println("Opening LAZ file: $filepath")
    dataset = LazIO.open(filepath)
    
    n_points = length(dataset)
    println("Pre-allocating memory for $n_points points...")
    
    xs = Vector{Float64}(undef, n_points)
    ys = Vector{Float64}(undef, n_points)
    zs = Vector{Float64}(undef, n_points)
    
    # Single-pass extraction using the iterator
    @inbounds for (i, p) in enumerate(dataset)
        xs[i] = p.x
        ys[i] = p.y
        zs[i] = p.z
    end
    
    return PointCloud((x=xs, y=ys, z=zs))
end

"""
    read_laz_classified(filepath::String) -> (PointCloud, Vector{Int})

Performs the same highly-optimized extraction as `read_laz`, but also returns 
an array of the ASPRS standard classification codes for each point.

Common ASPRS Codes:
- 2: Bare Earth (Ground)
- 3: Low Vegetation
- 4: Medium Vegetation
- 5: High Vegetation
- 6: Building
"""
function read_laz_classified(filepath::String)
    println("Opening classified LAZ file: $filepath")
    dataset = LazIO.open(filepath)
    
    n_points = length(dataset)
    println("Pre-allocating memory for $n_points points and classifications...")
    
    xs = Vector{Float64}(undef, n_points)
    ys = Vector{Float64}(undef, n_points)
    zs = Vector{Float64}(undef, n_points)
    classes = Vector{Int}(undef, n_points)
    
    @inbounds for (i, p) in enumerate(dataset)
        xs[i] = p.x
        ys[i] = p.y
        zs[i] = p.z
        classes[i] = Int(p.classification)
    end
    
    return PointCloud((x=xs, y=ys, z=zs)), classes
end

end
