module Visualization

using ..PointClouds
using GLMakie # Fast, interactive, GPU-accelerated plotting
using Colors

export plot_pointcloud, plot_dem_3d, plot_feature_map_2d, plot_dem_3d_turbo

"""
    plot_pointcloud(cloud::PointCloud, ground_mask::Union{BitVector, Nothing}=nothing; downsample=10)

Renders the raw 3D point cloud. If a ground mask from the Filtering module is provided,
it colors the ground brown and the non-ground (canopy/buildings) green.
Downsampling is crucial to prevent GPU memory crashes on massive .laz files.
"""
function plot_pointcloud(cloud::PointCloud, ground_mask::Union{BitVector, Nothing}=nothing; downsample=10)
    println("\nRendering 3D Point Cloud...")
    
    # Decimate the cloud for visualization performance
    idx = 1:downsample:length(cloud.x)
    xs, ys, zs = cloud.x[idx], cloud.y[idx], cloud.z[idx]
    
    fig = Figure(size = (1000, 800))
    ax = Axis3(fig[1, 1], title = "LiDAR Point Cloud", 
               xlabel = "X", ylabel = "Y", zlabel = "Elevation",
               aspect = :data) # Keeps spatial proportions realistic
    
    if isnothing(ground_mask)
        # Color by elevation (Z)
        scatter!(ax, xs, ys, zs, color=zs, colormap=:terrain, markersize=2)
    else
        mask_sub = ground_mask[idx]
        
        # Ground points in brown
        g_idx = findall(mask_sub)
        scatter!(ax, xs[g_idx], ys[g_idx], zs[g_idx], color=:saddlebrown, markersize=2)
        
        # Non-ground points in green
        ng_idx = findall(.!mask_sub)
        scatter!(ax, xs[ng_idx], ys[ng_idx], zs[ng_idx], color=:forestgreen, markersize=2)
    end
    
    display(fig)
    return fig
end

"""
    plot_dem_3d(dem::Matrix{Float64}; cell_size=1.0)

Renders the interpolated 2D DEM matrix as a continuous, interactive 3D surface.
"""
function plot_dem_3d(dem::Matrix{Float64}; cell_size=1.0)
    println("\nRendering 3D Terrain Surface...")
    
    cols, rows = size(dem)
    xs = 1:cell_size:(cols * cell_size)
    ys = 1:cell_size:(rows * cell_size)
    
    # Replace NaNs with a floor value for visualization, or Makie might drop the vertices
    clean_dem = copy(dem)
    min_z = minimum(filter(!isnan, clean_dem))
    replace!(clean_dem, NaN => min_z - 5.0) 
    
    fig = Figure(size = (1000, 800))
    ax = Axis3(fig[1, 1], title = "Digital Elevation Model (3D)",
               aspect = :data)
    
    surface!(ax, xs, ys, clean_dem, colormap=:cork, shading=FastShading)
    
    display(fig)
    return fig
end

"""
    plot_feature_map_2d(dem::Matrix{Float64}, features::Matrix{Int})

Overlays our classified archaeological features (Mounds, Ditches, Embankments) 
on top of the base DEM in a 2D top-down view.
"""
function plot_feature_map_2d(dem::Matrix{Float64}, features::Matrix{Int})
    println("\nRendering 2D Archaeological Feature Map...")
    
    fig = Figure(size = (1000, 1000))
    ax = Axis(fig[1, 1], title = "Archaeological Features", aspect = DataAspect())
    
    # Plot the base DEM in grayscale
    heatmap!(ax, dem, colormap=:grays)
    
    # Create a custom colormap for the features
    # 0: Transparent, 1: Mounds (Red), 2: Ditches (Blue), 3: Embankments (Magenta)
    feature_colors = [RGBA(0,0,0,0), RGBA(1,0,0,0.8), RGBA(0,0,1,0.8), RGBA(1,0,1,0.8)]
    
    heatmap!(ax, features, colormap=feature_colors, colorrange=(0, 3))
    
    display(fig)
    return fig
end

"""
    plot_dem_3d_turbo(dem::Matrix{Float64}; cell_size=1.0)

Renders the DEM exactly like the classic GIS elevation model.
Colors map to elevation (Blue -> Red) with artificial sun shading.
"""
function plot_dem_3d_turbo(dem::Matrix{Float64}; cell_size=1.0)
    println("\nRendering High-Contrast 3D Terrain Surface...")
    
    cols, rows = size(dem)
    xs = 1:cell_size:(cols * cell_size)
    ys = 1:cell_size:(rows * cell_size)
    
    # Replace NaNs with a floor value to create the "solid block" look 
    # seen on the edges of your image
    clean_dem = copy(dem)
    min_z = minimum(filter(!isnan, clean_dem))
    replace!(clean_dem, NaN => min_z - 10.0) 
    
    fig = Figure(size = (1200, 800))
    
    # Define a 3D axis with an orthographic-like perspective
    ax = Axis3(fig[1, 1], 
               title = "3D Elevation Model",
               elevation = pi/4, # 45-degree viewing angle
               azimuth = pi/4,
               aspect = (1, 1, 0.2)) # Squashes the Z-axis slightly so mountains don't look like spikes
    
    # The Magic happens here:
    # 1. :turbo or :jet gives that exact Blue -> Green -> Red rainbow
    # 2. Makie.Automatic() automatically maps the lowest Z to blue and highest to red
    # 3. shading = FastShading creates the shadows that define the ridges
    surface!(ax, xs, ys, clean_dem, 
             colormap = :turbo, 
             colorrange = Makie.Automatic(),
             shading = FastShading)
    
    display(fig)
    return fig
end

end # module Visualization