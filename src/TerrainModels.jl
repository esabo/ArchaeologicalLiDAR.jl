module TerrainModels

using PointClouds
using PointCloudRasterizers
using GeoArrays
using GeoInterface
using Extents
using DelaunayTriangulation
using NaturalNeighbours

export generate_dem, generate_dsm, save_raster

__init__() = DelaunayTriangulation.toggle_warn_on_dupes!()

struct GeoCloud
    cloud::PointCloud
end

GeoInterface.isgeometry(::Type{GeoCloud}) = true
GeoInterface.geomtrait(::GeoCloud) = GeoInterface.MultiPointTrait()
GeoInterface.ngeom(::GeoInterface.MultiPointTrait, gc::GeoCloud) = length(gc.cloud)
GeoInterface.getgeom(::GeoInterface.MultiPointTrait, gc::GeoCloud, i::Int) = (gc.cloud.x[i], gc.cloud.y[i], gc.cloud.z[i])

function GeoInterface.extent(::GeoInterface.MultiPointTrait, gc::GeoCloud)
    Extents.Extent(
        X=(minimum(gc.cloud.x), maximum(gc.cloud.x)), 
        Y=(minimum(gc.cloud.y), maximum(gc.cloud.y)), 
        Z=(minimum(gc.cloud.z), maximum(gc.cloud.z))
    )
end

Base.length(gc::GeoCloud) = length(gc.cloud)

function generate_dem(cloud::PointCloud, ground_mask::BitVector; cell_size=1.0)
    xs = cloud.x[ground_mask]
    ys = cloud.y[ground_mask]
    zs = cloud.z[ground_mask]
    
    # FIX: Extract the bounding box of the FULL cloud
    full_extent = GeoInterface.extent(GeoCloud(cloud))
    
    ground_cloud = PointCloud((x=xs, y=ys, z=zs))
    geo_cloud = GeoCloud(ground_cloud)
    
    # FIX: Pass the full extent as the `bbox` to force pixel-perfect grid alignment with the DSM
    grid_index = index(geo_cloud, (cell_size, cell_size); bbox=full_extent)
    dem_raster = reduce(grid_index, reducer=minimum)
    
    println("Building Delaunay TIN...")
    pts = vcat(xs', ys')
    tri = triangulate(pts)
    
    println("Constructing Natural Neighbor Interpolator...")
    itp = interpolate(tri, zs, derivatives=true)
    
    println("Rasterizing TIN onto grid...")
    matrix = dem_raster.A[:, :, 1]
    cols, rows = size(matrix)
    
    # FIX: Anchor the interpolation coordinates to the full bounding box
    xmin = full_extent.X[1]
    ymin = full_extent.Y[1]
    
    for c in 1:cols
        for r in 1:rows
            if ismissing(matrix[c, r])
                x = xmin + (c - 1) * cell_size + (cell_size / 2)
                y = ymin + (r - 1) * cell_size + (cell_size / 2)
                
                try
                    val = itp(x, y)
                    if !isnan(val)
                        matrix[c, r] = val
                    end
                catch
                    continue
                end
            end
        end
    end
    
    dem_raster.A[:, :, 1] = matrix
    return dem_raster
end

function generate_dsm(cloud::PointCloud; cell_size=1.0)
    geo_cloud = GeoCloud(cloud)
    grid_index = index(geo_cloud, (cell_size, cell_size))
    return reduce(grid_index, reducer=maximum)
end

function save_raster(raster, filepath::String)
    GeoArrays.write(filepath, raster)
    println("Successfully saved raster to: $filepath")
end

end # module TerrainModels