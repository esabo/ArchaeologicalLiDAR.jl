CELL_SIZE = 1.0 

# --- 2. Load Data ---
println("Loading LiDAR file...")
cloud = PointCloud(FILE_PATH)
println("Loaded $(length(cloud)) points.")

# --- 3. Run Pipeline ---
println("Generating DSM (Before)...")
dsm = generate_dsm(cloud; cell_size=CELL_SIZE)

println("Running PMF Ground Filter...")
ground_mask = progressive_morphological_filter(cloud; 
    cell_size=CELL_SIZE, 
    max_window_radius=30,  
    slope=0.15, 
    initial_distance=0.5, 
    max_distance=2.0       
)

println("Generating DEM via Delaunay TIN...")
dem = generate_dem(cloud, ground_mask; cell_size=CELL_SIZE)

# --- 4. Prepare Data for Plotting ---
println("Preparing 3D visualization...")

dsm_matrix = dsm.A[:, :, 1]
dsm_plot = map(x -> ismissing(x) ? NaN : Float64(x), dsm_matrix)

dem_matrix = dem.A[:, :, 1]
dem_plot = map(x -> ismissing(x) ? NaN : Float64(x), dem_matrix)

xmin, xmax = minimum(cloud.x), maximum(cloud.x)
ymin, ymax = minimum(cloud.y), maximum(cloud.y)

x_range = range(xmin, xmax, length=size(dsm_matrix, 1))
y_range = range(ymin, ymax, length=size(dsm_matrix, 2))

# --- 5. Render Plot ---
fig = Figure(size = (1200, 600))

ax1 = Axis3(fig[1, 1], title="Before: DSM (Canopy & Buildings)", 
            elevation=0.5, azimuth=0.5)
surface!(ax1, x_range, y_range, dsm_plot, colormap=:terrain, nan_color=:transparent)

ax2 = Axis3(fig[1, 2], title="After: DEM (TIN Interpolated)", 
            elevation=0.5, azimuth=0.5)
surface!(ax2, x_range, y_range, dem_plot, colormap=:terrain, nan_color=:transparent)

on(ax1.azimuth) do az; ax2.azimuth[] = az; end
on(ax1.elevation) do el; ax2.elevation[] = el; end
on(ax2.azimuth) do az; ax1.azimuth[] = az; end
on(ax2.elevation) do el; ax1.elevation[] = el; end

println("Launching interactive viewer...")
display(fig)

readline()