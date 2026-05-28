using DelimitedFiles
using ArchaeologicalLiDAR
using PointClouds
using Images, FileIO

# 1. Load the raw data
raw_data = readdlm("data/samp11.txt")
xs = Float64.(raw_data[:, 1])
ys = Float64.(raw_data[:, 2])
zs = Float64.(raw_data[:, 3])
master_cloud = PointCloud((x=xs, y=ys, z=zs))

# 2. Extract the bare earth using our highly-tuned H-CSF shield
println("Extracting bare earth points...")
is_ground = hierarchical_cloth_simulation_filter(master_cloud; 
    coarse_res=2.0, coarse_rig=4, coarse_dist=2.0,
    fine_res=1.0, fine_rig=2, fine_dist=0.5
)

# 3. Filter down to ONLY the ground points
ground_idx = findall(is_ground)
gx = xs[ground_idx]
gy = ys[ground_idx]
gz = zs[ground_idx]

# 4. Generate the DEM grid (1-meter resolution, 5-meter search radius)
dem, origin_x, origin_y, res = generate_dem_idw(gx, gy, gz; 
                                                resolution=1.0, 
                                                radius=5.0, 
                                                power=2.0)

# 5. Output some basic statistics about the generated terrain
valid_pixels = count(!isnan, dem)
total_pixels = length(dem)
println("DEM Statistics:")
println("  - Total Grid Cells: $total_pixels")
println("  - Valid Elevations: $valid_pixels ($(round(valid_pixels/total_pixels*100, digits=1))%)")
println("  - Min Elevation:    $(minimum(filter(!isnan, dem)))")
println("  - Max Elevation:    $(maximum(filter(!isnan, dem)))")

# 6. Compute the Local Relief Model (LRM)
# A radius of 5 pixels (5 meters) creates an 11x11 smoothing window. 
# This is perfect for highlighting walls/ditches that are 1 to 4 meters wide.
lrm = calculate_lrm(dem; smoothing_radius=5)

# 7. Output LRM Statistics
lrm_valid = filter(!isnan, lrm)
println("\nLRM Statistics:")
println("  - Mean Deviation:   $(round(sum(lrm_valid)/length(lrm_valid), digits=4))m")
println("  - Deepest Ditch:    $(round(minimum(lrm_valid), digits=2))m")
println("  - Highest Wall/Bump: $(round(maximum(lrm_valid), digits=2))m")

# 8. Generate Hillshade from the LRM
# Azimuth 315 (North-West) and Altitude 45 is the standard archaeological baseline
shade_matrix = generate_hillshade(lrm; azimuth=315.0, altitude=45.0, cell_size=res)

# 9. Save to Disk as an Image
println("\nSaving output to disk...")

# Convert the 0-255 scale into standard image color formats
# We transpose the matrix (shade_matrix') because Julia arrays are Column-Major 
# but images are saved Row-Major.
image_data = colorview(Gray, shade_matrix' ./ 255.0)

# Fill NaNs (empty space) with solid black so the image saves cleanly
image_data_clean = map(c -> isnan(gray(c)) ? Gray(0.0) : c, image_data)

save("lrm_hillshade.png", image_data_clean)
println("SUCCESS: Saved lrm_hillshade.png to your project folder!")

# 8. Clean up the LRM for Human Eyes
println("\nPost-processing LRM for visual contrast...")

# Extract only valid data to find real local standard deviations
lrm_clean = copy(lrm)

# CRITICAL STEP: Clamp the extreme outliers (the 13m buildings and -25m holes)
# This forces the 0-255 grayscale to focus entirely on subtle 0.5m to 2.0m features.
clamp_threshold = 2.0 # meters
for i in eachindex(lrm_clean)
    if !isnan(lrm_clean[i])
        lrm_clean[i] = max(-clamp_threshold, min(clamp_threshold, lrm_clean[i]))
    end
end

# 9. Generate Hillshade with Vertical Exaggeration
# We multiply the terrain by a z_factor (e.g., 3.0) to artificially steepen 
# the slopes and cast dramatic, deep shadows.
z_factor = 3.0
shade_matrix = generate_hillshade(lrm_clean .* z_factor; azimuth=315.0, altitude=35.0, cell_size=res)

# 10. Save a high-contrast image
image_data = colorview(Gray, shade_matrix' ./ 255.0)
image_data_clean = map(c -> isnan(gray(c)) ? Gray(0.1) : c, image_data) # Dark grey background for empty space

save("lrm_hillshade_enhanced.png", image_data_clean)
println("SUCCESS: Saved lrm_hillshade_enhanced.png!")

# # 11. Run Automated Feature Detection (Keeping only the top 15% most severe edges)
# edge_matrix = Archaeology.detect_linear_features(lrm_clean; threshold_percentile=0.85)

# # 12. Save the Binarized Feature Map
# println("\nSaving binarized feature map to disk...")

# # Invert so edges are black (0.0) and empty space is white (1.0)
# edge_image = colorview(Gray, 1.0 .- edge_matrix')
# edge_image_clean = map(c -> isnan(gray(c)) ? Gray(1.0) : c, edge_image)

# save("lrm_detected_features_binary.png", edge_image_clean)
# println("SUCCESS: Saved lrm_detected_features_binary.png!")

# 11. Run 3D Sky-View Factor (16 directions, 10-meter search radius)
# A 10-meter radius is perfect for catching large foundation pads and road cuts
svf_matrix = Archaeology.calculate_sky_view_factor(lrm_clean; search_radius=10, num_dirs=16, cell_size=res)

# 12. Save the SVF Map
println("\nSaving Sky-View Factor map to disk...")

# SVF naturally scales from 0.0 to 1.0, so it maps perfectly to a grayscale image without any hacks.
svf_image = colorview(Gray, svf_matrix')
svf_image_clean = map(c -> isnan(gray(c)) ? Gray(0.0) : c, svf_image) # Black background

save("lrm_svf_features.png", svf_image_clean)
println("SUCCESS: Saved lrm_svf_features.png!")

# 11. Run Laplacian of Gaussian to find 3-meter circular blobs
blob_matrix = Archaeology.detect_circular_features_log(lrm_clean; target_radius=3.0, cell_size=res)

# 12. Save the Blob Map
println("\nSaving LoG Circular Feature map to disk...")

# We only care about positive responses (mounds). We will clamp the noise.
blob_clean = copy(blob_matrix)
for i in eachindex(blob_clean)
    if !isnan(blob_clean[i])
        # Only keep strong positive "blob" resonance, zero out everything else
        blob_clean[i] = max(0.0, blob_clean[i])
    end
end

# Scale the output for the image
max_blob = maximum(filter(!isnan, blob_clean))
if max_blob > 0
    blob_image = colorview(Gray, blob_clean' ./ max_blob)
else
    blob_image = colorview(Gray, zeros(size(blob_clean')))
end

blob_image_out = map(c -> isnan(gray(c)) ? Gray(0.0) : c, blob_image)

save("lrm_log_circles.png", blob_image_out)
println("SUCCESS: Saved lrm_log_circles.png!")

# 11. Run 3D Scale-Space Blob Detection (1m to 8m radii)
scale_matrix = Archaeology.detect_features_scale_space(lrm_clean; 
                                           min_radius=1.0, 
                                           max_radius=8.0, 
                                           step_radius=1.0, 
                                           threshold=0.5, # Strict threshold for strong signals
                                           cell_size=res)

# 12. Save the Multi-Scale Map
println("\nSaving Scale-Space map to disk...")

# We will map the RADIUS of the detected blob to the brightness of the pixel.
# A 8-meter mound will be bright white, a 2-meter posthole will be dark gray.
max_rad = maximum(filter(!isnan, scale_matrix); init=1.0) 
scale_image = colorview(Gray, scale_matrix' ./ max_rad)

# Black background for empty space
scale_image_out = map(c -> isnan(gray(c)) ? Gray(0.0) : c, scale_image)

save("lrm_scale_space_blobs.png", scale_image_out)
println("SUCCESS: Saved lrm_scale_space_blobs.png!")
# the output image will be mostly pitch black, but punctuated by isolated pixels. Those pixels represent the absolute geometric center of a perfectly circular mound or ditch, and the brightness of that single pixel tells you exactly how large the footprint of the structure is.

# 13. Professional GIS Export

# To anchor the top-left corner, we need the maximum Y coordinate
origin_ymax = origin_y + (size(dem, 2) * res)

# The Stuttgart samp11 dataset is projected in a local German grid.
# If we were using raw GPS data, we would use EPSG:4326 (WGS84) or the local UTM zone.
# We will use EPSG:0 here to indicate a raw Cartesian local grid.
export_epsg = 0 

export_geotiff("stuttgart_bare_earth_dem.tif", dem, origin_x, origin_ymax, res, epsg_code=export_epsg)
export_geotiff("stuttgart_micro_topography_lrm.tif", lrm_clean, origin_x, origin_ymax, res, epsg_code=export_epsg)
export_geotiff("stuttgart_sky_view_factor.tif", svf_matrix, origin_x, origin_ymax, res, epsg_code=export_epsg)

# 14. Machine Learning: Random Forest Classification

# 14. Machine Learning: Random Forest Classification

# Clean the scale matrix: replace NaNs with 0.0 so they don't break the ML pipeline
scale_clean = copy(scale_matrix)
for i in eachindex(scale_clean)
    if isnan(scale_clean[i])
        scale_clean[i] = 0.0
    end
end

# Create the Feature Stack (LRM, SVF, Cleaned LoG)
feature_stack = [lrm_clean, svf_matrix, scale_clean]
cols, rows = size(lrm_clean)

training_labels = fill(0, cols, rows)

println("\nGenerating synthetic training labels...")
for r in 1:rows, c in 1:cols
    # Only skip if the core terrain metrics are missing
    if isnan(lrm_clean[c, r]) || isnan(svf_matrix[c, r])
        continue
    end
    
    # 1. Natural Ground
    if abs(lrm_clean[c, r]) < 0.3 && svf_matrix[c, r] > 0.90
        if rand() < 0.1
            training_labels[c, r] = 1 
        end
    end
    
    # 2. Anomaly
    if abs(lrm_clean[c, r]) > 0.5 && svf_matrix[c, r] < 0.85
        training_labels[c, r] = 2
    end
end

count_natural = count(==(1), training_labels)
count_anomaly = count(==(2), training_labels)
println("Labels generated: $count_natural Natural Ground, $count_anomaly Anomalies")

# Train the Random Forest
rf_model = Archaeology.train_terrain_classifier(feature_stack, training_labels; n_trees=50)

# Predict the entire landscape
classification_map = Archaeology.predict_terrain(rf_model, feature_stack)

# 15. Save the ML Classification to Disk
println("\nSaving AI Classification Map...")

using Colors
colored_map = fill(RGB(0.0, 0.0, 0.0), cols, rows)
for r in 1:rows, c in 1:cols
    if classification_map[c, r] == 1
        colored_map[c, r] = RGB(1.0, 1.0, 1.0)
    elseif classification_map[c, r] == 2
        colored_map[c, r] = RGB(1.0, 0.0, 0.0)
    end
end

save("lrm_ai_classification.png", colored_map')
println("SUCCESS: Pipeline complete. AI map saved to lrm_ai_classification.png!")

# 16. Roman Road Detection: Hough Transform

# First, ensure we have a crisp binarized edge map (we built this function earlier)
# We use a very strict threshold (0.95) so we only feed the strongest topological cuts into the voter
binary_edges = Archaeology.detect_linear_features(lrm_clean; threshold_percentile=0.95)

# Run the transform
accumulator_matrix = Archaeology.hough_transform(binary_edges; theta_res=1.0)

# 17. Save the Hough Voting Space as an Image
println("\nSaving Hough Accumulator Space...")

# The accumulator is just a matrix of integers (votes). 
# We scale it relative to the maximum number of votes so the brightest pixel = the longest straight line.
max_votes = maximum(accumulator_matrix)
hough_image = colorview(Gray, accumulator_matrix ./ max_votes)

save("lrm_hough_accumulator.png", hough_image)
println("SUCCESS: Saved lrm_hough_accumulator.png!")

# 18. Extract and Draw the Lines

# Find any line that has at least 150 perfectly aligned pixels
# You may need to tune this threshold up or down depending on your accumulator peaks
winning_lines = Archaeology.extract_hough_lines(accumulator_matrix; vote_threshold=50, theta_res=1.0)

# Draw the lines onto a Cartesian matrix that matches our original map size
line_canvas = Archaeology.draw_hough_lines(size(binary_edges), winning_lines)

# 19. Save the Final Line Detection Overlay
println("\nSaving Hough Line Map to disk...")

using Colors

cols, rows = size(binary_edges)
overlay_image = fill(RGB(0.0, 0.0, 0.0), cols, rows)

for r in 1:rows, c in 1:cols
    # Draw the original raw edge pixels in faint grey so we have context
    if binary_edges[c, r] > 0.5
        overlay_image[c, r] = RGB(0.3, 0.3, 0.3)
    end
    
    # Draw the mathematically proven Hough lines in bright magenta
    if line_canvas[c, r] > 0.5
        overlay_image[c, r] = RGB(1.0, 0.0, 1.0)
    end
end

# Invert the background to white for easier viewing (pure black becomes pure white)
overlay_clean = map(c -> c == RGB(0.0, 0.0, 0.0) ? RGB(1.0, 1.0, 1.0) : c, overlay_image)

save("lrm_hough_lines_detected.png", overlay_clean')
println("SUCCESS: Saved lrm_hough_lines_detected.png!")

# 18. Extract Finite Line Segments
# Generate candidate trajectories from the accumulator
winning_lines = Archaeology.extract_hough_lines(accumulator_matrix; vote_threshold=40, theta_res=1.0)

# Walk the edges to extract physical start/stop coordinates
# A segment must be at least 15 pixels long, and can bridge gaps up to 4 pixels wide.
finite_segments = Archaeology.extract_line_segments(binary_edges, winning_lines; 
                                        min_line_length=15.0, 
                                        max_line_gap=4)

# Draw the segments onto a blank canvas
segment_canvas = Archaeology.draw_finite_segments(size(binary_edges), finite_segments)

# 19. Save the Final Segmented Map
println("\nSaving Finite Segments Map to disk...")

using Colors
cols, rows = size(binary_edges)
overlay_image = fill(RGB(0.0, 0.0, 0.0), cols, rows)

for r in 1:rows, c in 1:cols
    # Draw original edges in faint grey
    if binary_edges[c, r] > 0.5
        overlay_image[c, r] = RGB(0.3, 0.3, 0.3)
    end
    
    # Draw the finite detected segments in bright cyan
    if segment_canvas[c, r] > 0.5
        overlay_image[c, r] = RGB(0.0, 1.0, 1.0)
    end
end

overlay_clean = map(c -> c == RGB(0.0, 0.0, 0.0) ? RGB(1.0, 1.0, 1.0) : c, overlay_image)

save("lrm_finite_segments_detected.png", overlay_clean')
println("SUCCESS: Saved lrm_finite_segments_detected.png!")