using DelimitedFiles
using PointClouds
using ArchaeologicalLiDAR
using GLMakie

# --- 1. Load the Raw Data ---
println("=========================================")
println("   Archaeological LiDAR Master Pipeline")
println("=========================================")

FILE_PATH = "data/samp11.txt"
println("Loading raw point cloud from: $FILE_PATH")

raw_data = readdlm(FILE_PATH)
xs = Float64.(raw_data[:, 1])
ys = Float64.(raw_data[:, 2])
zs = Float64.(raw_data[:, 3])
cloud = PointCloud((x=xs, y=ys, z=zs))

# --- 2. Ground Filtering ---
println("\n[Phase 1: Stripping Canopy]")
# We use the ultimate hybrid filter to surgically remove buildings and trees
is_ground = hybrid_csf_tin_filter(cloud;
    c_res=2.0, c_rig=4, c_dist=2.0,
    f_res=1.0, f_rig=2, f_dist=0.5,
    tin_max_dist=1.5, tin_max_angle_deg=35.0, tin_max_iters=15,
    sor_k=10, sor_mult=2.5
)

# Render the point cloud classification (Ground = Brown, Canopy = Green)
println("Launching 3D Point Cloud Visualizer...")
fig_cloud = plot_pointcloud(cloud, is_ground; downsample=5)

# --- 3. DEM Generation ---
println("\n[Phase 2: Generating Digital Elevation Model]")
ground_idx = findall(is_ground)
gx = xs[ground_idx]
gy = ys[ground_idx]
gz = zs[ground_idx]

dem, origin_x, origin_y, res = generate_dem_idw(gx, gy, gz; 
                                                resolution=1.0, 
                                                radius=5.0, 
                                                power=2.0)

# Fill any small remaining NaN holes so the 3D surface mesh renders perfectly
dem_filled = ArchaeologicalLiDAR.Filtering.fill_missing_raster!(dem)

# Render the classic 3D Heat Map
println("Launching High-Contrast 3D Terrain Model...")
fig_dem = plot_dem_3d_turbo(dem_filled; cell_size=res)

# --- 4. Archaeological Feature Extraction ---
println("\n[Phase 3: Deep Terrain Analysis]")

# A. Local Relief Model (LRM) - Isolating Microtopography
println("Computing Local Relief Model...")
lrm = calculate_lrm(dem_filled; smoothing_radius=5)

# B. D-Infinity Hydrology - Finding ancient water networks
println("Running D-Infinity Hydrological Routing...")
_, flow_acc = calculate_dinfinity_flow(dem_filled; cell_size=res)

# C. Topographic Openness - Finding mounds and ditches
println("Computing Angular Openness...")
pos_openness, neg_openness = ArchaeologicalLiDAR.Archaeology.calculate_openness(dem_filled; search_radius=10, num_dirs=16, cell_size=res)

# D. Automated Feature Synthesis
println("Classifying structural ruins...")
feature_map = ArchaeologicalLiDAR.Archaeology.extract_archaeological_features(dem_filled; cell_size=res)

# Render the 2D Top-Down Architectural Blueprint
println("Launching 2D Archaeological Feature Map...")
fig_features = plot_feature_map_2d(dem_filled, feature_map)

println("\nPipeline Complete. GLMakie visualization windows are active.")

using GLMakie

println("Preparing DEM for 3D rendering...")

# 1. Clean up the DEM for the visualizer
# GLMakie's surface plot needs a continuous mesh, so we drop the NaNs (the empty building footprints) 
# down slightly below the lowest point of the map to create that "solid block" foundation look.
visual_dem = copy(dem_filled)
min_elev = minimum(filter(!isnan, visual_dem))
replace!(visual_dem, NaN => min_elev - 2.0)

# 2. Map the physical coordinates
cols, rows = size(visual_dem)
xs = 1:res:(cols * res)
ys = 1:res:(rows * res)

# 3. Build the interactive scene
fig = Figure(size = (1200, 800))

# We set the aspect ratio to (1, 1, 0.3) to compress the Z-axis. 
# Otherwise, the steep Stuttgart hills will look like needles.
ax = Axis3(fig[1, 1], 
           title = "ISPRS Samp11 - Stuttgart 3D Elevation Model",
           elevation = pi/6,   # Viewing angle from the horizon
           azimuth = pi/4,     # Rotation angle
           aspect = (1, 1, 0.3)) 

# 4. Render the high-contrast surface
println("Launching GLMakie Interactive Window...")
surface!(ax, xs, ys, visual_dem, 
         colormap = :turbo, 
         colorrange = Makie.Automatic(),
         shading = FastShading)

display(fig)

println("Generating Digital Surface Model (DSM) with buildings...")

using GLMakie

println("--- Finalizing Perfect 3D DSM ---")

# 1. Start completely fresh
dsm_res = 1.0
min_x, max_x = minimum(xs), maximum(xs)
min_y, max_y = minimum(ys), maximum(ys)

dsm_cols = floor(Int, (max_x - min_x) / dsm_res) + 1
dsm_rows = floor(Int, (max_y - min_y) / dsm_res) + 1
dsm_fresh = fill(NaN, dsm_cols, dsm_rows)

# 2. Rasterize the points
for i in 1:length(xs)
    c = floor(Int, (xs[i] - min_x) / dsm_res) + 1
    r = floor(Int, (ys[i] - min_y) / dsm_res) + 1
    if 1 <= c <= dsm_cols && 1 <= r <= dsm_rows
        if isnan(dsm_fresh[c, r]) || zs[i] > dsm_fresh[c, r]
            dsm_fresh[c, r] = zs[i]
        end
    end
end

# 3. Gap Filler (Only 5 passes, NO purple floor added at the end!)
println("Patching canopy gaps...")
for iter in 1:5 
    temp = copy(dsm_fresh)
    for r in 1:dsm_rows, c in 1:dsm_cols
        if isnan(dsm_fresh[c, r])
            max_n = -Inf
            has_n = false
            for dr in -1:1, dc in -1:1
                nr, nc = r + dr, c + dc
                if 1 <= nc <= dsm_cols && 1 <= nr <= dsm_rows
                    val = dsm_fresh[nc, nr]
                    if !isnan(val)
                        if val > max_n
                            max_n = val
                            has_n = true
                        end
                    end
                end
            end
            if has_n
                temp[c, r] = max_n
            end
        end
    end
    global dsm_fresh = temp
end

# 4. Calculate the perfect visual aspect ratio
# We keep X and Y proportional to the real grid, but stretch Z by 0.5 to make buildings pop
y_ratio = dsm_rows / dsm_cols
custom_aspect = (1.0, y_ratio, 0.5) 

# 5. Render
println("Launching Final DSM Window...")
fig_final = Figure(size = (1200, 800))
ax_final = Axis3(fig_final[1, 1], 
           title = "Stuttgart DSM (Buildings & Canopy - True Scale)",
           elevation = pi/6,   
           azimuth = pi/4,     
           aspect = custom_aspect) 
           
# Notice we are passing dsm_fresh, which still has NaNs in the empty space!
surface!(ax_final, 1:dsm_res:(dsm_cols * dsm_res), 1:dsm_res:(dsm_rows * dsm_res), dsm_fresh, 
         colormap = :turbo, 
         colorrange = Makie.Automatic(),
         shading = FastShading)

display(fig_final)
