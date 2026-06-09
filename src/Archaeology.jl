module Archaeology

export generate_hillshade, detect_linear_features, calculate_sky_view_factor, detect_circular_features_log,
    detect_features_scale_space, export_geotiff, train_terrain_classifier, predict_terrain, hough_transform,
    extract_hough_lines, draw_hough_lines, extract_line_segments, draw_finite_segments, template_match_ncc,
    extract_archaeological_features, frangi_vesselness_2d, calculate_tpi, calculate_fractal_dimension_semivariance,
    calculate_viewshed, calculate_solar_insolation, archaeo_horizon_mask, intervisibility_network,
    detect_echo_surfaces, calculate_openness, aco_pathfinder, create_pyramid_template, match_topographic_template

using DecisionTree     # Required for train_terrain_classifier and predict_terrain
using ArchGDAL         # Required for export_geotiff
using Statistics       # Required for mean in match_topographic_template (NCC)
using Base.Threads     # Required for @threads in viewshed and template matching
using ProgressMeter    # Required for @showprogress in ACO and line detection

function generate_hillshade(dem::Matrix{Float64}; azimuth=315.0, altitude=45.0, cell_size=1.0)
    println("\n=========================================")
    println("   Generating Hillshade Illumination")
    println("=========================================")
    
    cols, rows = size(dem)
    hillshade = fill(NaN, cols, rows)
    
    # Convert sun angles to math-friendly radians
    zenith_rad = deg2rad(90.0 - altitude)
    
    # Convert geographic azimuth (North=0) to mathematical azimuth (East=0, counter-clockwise)
    math_azimuth = 360.0 - azimuth + 90.0
    if math_azimuth >= 360.0
        math_azimuth -= 360.0
    end
    azimuth_rad = deg2rad(math_azimuth)
    
    p = Progress(rows - 2, dt=0.2, desc="Casting Shadows... ", color=:white)
    
    # We skip the 1-pixel outer border where we don't have a full 3x3 neighborhood
    Threads.@threads for r in 2:(rows - 1)
        for c in 2:(cols - 1)
            # Ensure the center and all orthogonal neighbors are valid data
            if isnan(dem[c, r]) || isnan(dem[c-1, r]) || isnan(dem[c+1, r]) || 
               isnan(dem[c, r-1]) || isnan(dem[c, r+1])
                continue
            end
            
            # Central Difference Method for dz/dx and dz/dy
            dz_dx = (dem[c+1, r] - dem[c-1, r]) / (2.0 * cell_size)
            dz_dy = (dem[c, r-1] - dem[c, r+1]) / (2.0 * cell_size)
            
            # Calculate Slope and Aspect
            slope_rad = atan(sqrt(dz_dx^2 + dz_dy^2))
            
            aspect_rad = 0.0
            if dz_dx != 0.0
                aspect_rad = atan(dz_dy, -dz_dx)
                if aspect_rad < 0.0
                    aspect_rad += 2.0 * pi
                end
            elseif dz_dy > 0.0
                aspect_rad = pi / 2.0
            elseif dz_dy < 0.0
                aspect_rad = 2.0 * pi - (pi / 2.0)
            end
            
            # Calculate final illumination (0 to 255)
            shade = 255.0 * ((cos(zenith_rad) * cos(slope_rad)) + 
                             (sin(zenith_rad) * sin(slope_rad) * cos(azimuth_rad - aspect_rad)))
            
            # Clamp values to valid grayscale limits
            hillshade[c, r] = max(0.0, min(255.0, shade))
        end
        next!(p)
    end
    
    println("\nHillshade generation complete.")
    return hillshade
end

function detect_linear_features(lrm::Matrix{Float64}; threshold_percentile=0.85)
    println("\n=========================================")
    println("   Computer Vision: Binarized Edge Detection")
    println("=========================================")
    
    cols, rows = size(lrm)
    edges = fill(NaN, cols, rows)
    smoothed_lrm = copy(lrm)
    
    # 1. Quick Mean Blur to kill micro-noise
    for r in 2:(rows - 1), c in 2:(cols - 1)
        if !isnan(lrm[c, r])
            sum_val = 0.0
            valid_count = 0
            for wr in -1:1, wc in -1:1
                val = lrm[c+wc, r+wr]
                if !isnan(val)
                    sum_val += val
                    valid_count += 1
                end
            end
            smoothed_lrm[c, r] = sum_val / valid_count
        end
    end
    
    # 2. Sobel Edge Detection (100% Thread-Safe)
    Threads.@threads for r in 2:(rows - 1)
        for c in 2:(cols - 1)
            if isnan(smoothed_lrm[c, r])
                continue
            end
            
            p1 = smoothed_lrm[c-1, r-1]; p2 = smoothed_lrm[c, r-1]; p3 = smoothed_lrm[c+1, r-1]
            p4 = smoothed_lrm[c-1, r];                               p6 = smoothed_lrm[c+1, r]
            p7 = smoothed_lrm[c-1, r+1]; p8 = smoothed_lrm[c, r+1]; p9 = smoothed_lrm[c+1, r+1]
            
            if any(isnan, (p1, p2, p3, p4, p6, p7, p8, p9)); continue; end
            
            gx = (-1*p1) + (1*p3) + (-2*p4) + (2*p6) + (-1*p7) + (1*p9)
            gy = (1*p1) + (2*p2) + (1*p3) + (-1*p7) + (-2*p8) + (-1*p9)
            
            # Write directly to the pre-allocated matrix. No pushing allowed!
            edges[c, r] = sqrt(gx^2 + gy^2)
        end
    end
    
    # 3. Binary Thresholding
    # Safely extract all the non-NaN magnitudes AFTER the threads are done
    magnitudes = filter(!isnan, edges)
    
    if isempty(magnitudes)
        return edges
    end
    
    sort!(magnitudes)
    cutoff_idx = max(1, floor(Int, length(magnitudes) * threshold_percentile))
    hard_cutoff = magnitudes[cutoff_idx]
    
    for i in eachindex(edges)
        if !isnan(edges[i])
            edges[i] = edges[i] > hard_cutoff ? 1.0 : 0.0
        end
    end
    
    println("\nEdge detection complete. Filtered top $(round((1.0 - threshold_percentile)*100, digits=1))% of gradients.")
    return edges
end

function calculate_sky_view_factor(dem::Matrix{Float64}; search_radius=10, num_dirs=16, cell_size=1.0)
    println("\n=========================================")
    println("   Computing Sky-View Factor (SVF)")
    println("=========================================")
    
    cols, rows = size(dem)
    svf = fill(NaN, cols, rows)
    
    # Pre-calculate the ray directions (dx, dy)
    angles = range(0, 2pi, length=num_dirs + 1)[1:end-1]
    dx = cos.(angles)
    dy = sin.(angles)
    
    p = Progress(rows - 2, dt=0.2, desc="Casting SVF Rays... ", color=:cyan)
    
    Threads.@threads for r in 2:(rows-1)
        for c in 2:(cols-1)
            z_center = dem[c, r]
            if isnan(z_center)
                continue
            end
            
            sum_cos_gamma = 0.0
            
            # Cast a ray in each of the 16 directions
            for d in 1:num_dirs
                max_tan_gamma = 0.0 # Tan is faster to compute in the loop than Angle
                
                # Step outward along the ray up to the search radius
                for step in 1:search_radius
                    # Calculate the grid coordinate we are checking
                    nc = round(Int, c + step * dx[d])
                    nr = round(Int, r + step * dy[d])
                    
                    # Stop the ray if it hits the edge of the map
                    if nc < 1 || nc > cols || nr < 1 || nr > rows
                        break
                    end
                    
                    z_target = dem[nc, nr]
                    if isnan(z_target)
                        continue
                    end
                    
                    # Calculate elevation difference and physical distance
                    dz = z_target - z_center
                    if dz > 0 # Only care if terrain goes UP (blocking the sky)
                        dist = step * cell_size
                        tan_gamma = dz / dist
                        if tan_gamma > max_tan_gamma
                            max_tan_gamma = tan_gamma
                        end
                    end
                end
                
                # Convert the max tangent back to an angle, then to cosine for the formula
                gamma = atan(max_tan_gamma)
                sum_cos_gamma += cos(gamma)
            end
            
            # Average the sky visibility across all directions
            svf[c, r] = sum_cos_gamma / num_dirs
        end
        next!(p)
    end
    
    println("\nSky-View Factor computation complete.")
    return svf
end

function detect_circular_features_log(dem::Matrix{Float64}; target_radius=3.0, cell_size=1.0)
    println("\n=========================================")
    println("   Computer Vision: LoG Blob Detection")
    println("=========================================")
    
    cols, rows = size(dem)
    blobs = fill(NaN, cols, rows)
    
    # 1. Dynamically build the Mexican Hat Kernel
    # Sigma (standard deviation) defines the width of the bell curve
    sigma = target_radius / sqrt(2.0)
    
    # The kernel needs to be large enough to hold the whole "sombrero" (typically 6*sigma)
    k_size = max(3, ceil(Int, 6 * sigma))
    if iseven(k_size); k_size += 1; end # Force an odd number so it has a perfect center
    
    half_k = k_size ÷ 2
    kernel = zeros(k_size, k_size)
    
    println("Building $(k_size)x$(k_size) Mexican Hat kernel for a $(target_radius)m radius...")
    
    for i in 1:k_size, j in 1:k_size
        x = (j - half_k - 1) * cell_size
        y = (i - half_k - 1) * cell_size
        
        term = (x^2 + y^2) / (2.0 * sigma^2)
        # We invert the sign so positive bumps (mounds) yield positive responses
        kernel[i, j] = (1.0 / (pi * sigma^4)) * (1.0 - term) * exp(-term)
    end
    
    # Force the kernel to sum exactly to zero so flat ground = 0.0
    kernel .-= sum(kernel) / (k_size^2)
    
    p = Progress(rows - 2*half_k, dt=0.2, desc="Hunting for circles... ", color=:green)
    
    # 2. Convolve the Sombrero across the DEM
    Threads.@threads for r in (1 + half_k):(rows - half_k)
        for c in (1 + half_k):(cols - half_k)
            if isnan(dem[c, r])
                continue
            end
            
            response = 0.0
            valid = true
            
            # Slide the kernel over the local neighborhood
            for kr in -half_k:half_k, kc in -half_k:half_k
                val = dem[c + kc, r + kr]
                if isnan(val)
                    valid = false
                    break
                end
                response += val * kernel[kr + half_k + 1, kc + half_k + 1]
            end
            
            if valid
                blobs[c, r] = response
            end
        end
        next!(p)
    end
    
    println("\nLoG detection complete.")
    return blobs
end

function detect_features_scale_space(dem::Matrix{Float64}; 
                                     min_radius=1.0, max_radius=8.0, step_radius=1.0, 
                                     cell_size=1.0, threshold=0.1)
    
    radii = collect(min_radius:step_radius:max_radius)
    num_scales = length(radii)
    cols, rows = size(dem)
    
    println("\n=========================================")
    println("   Building Scale-Space Cube ($(num_scales) scales)")
    println("=========================================")
    
    # 1. Allocate the 3D Scale-Space Matrix (X, Y, Sigma)
    cube = fill(NaN, cols, rows, num_scales)
    
    # 2. Convolve the DEM at every single scale
    for s in 1:num_scales
        r_target = radii[s]
        sigma = r_target / sqrt(2.0)
        
        k_size = max(3, ceil(Int, 6 * sigma))
        if iseven(k_size); k_size += 1; end
        half_k = k_size ÷ 2
        
        kernel = zeros(k_size, k_size)
        for i in 1:k_size, j in 1:k_size
            x = (j - half_k - 1) * cell_size
            y = (i - half_k - 1) * cell_size
            term = (x^2 + y^2) / (2.0 * sigma^2)
            
            # SCALE-NORMALIZED LoG: We divide by pi*sigma^2 instead of sigma^4
            kernel[i, j] = (1.0 / (pi * sigma^2)) * (1.0 - term) * exp(-term)
        end
        kernel .-= sum(kernel) / (k_size^2) # Zero-sum to ignore flat ground
        
        println(" -> Layer $s/$num_scales: Convolving $(r_target)m radius (Kernel: $(k_size)x$(k_size))...")
        
        Threads.@threads for r in (1 + half_k):(rows - half_k)
            for c in (1 + half_k):(cols - half_k)
                if isnan(dem[c, r]); continue; end
                
                response = 0.0
                valid = true
                for kr in -half_k:half_k, kc in -half_k:half_k
                    val = dem[c + kc, r + kr]
                    if isnan(val)
                        valid = false
                        break
                    end
                    response += val * kernel[kr + half_k + 1, kc + half_k + 1]
                end
                if valid
                    cube[c, r, s] = response
                end
            end
        end
    end
    
    # 3. 3D Non-Maximum Suppression (Find the absolute peak in X, Y, and Scale)
    println("\nExtracting 3D Local Maxima (Blobs)...")
    
    # We will output a 2D map where the pixel value equals the RADIUS of the detected circle
    detected_radii = fill(NaN, cols, rows)
    
    # We thread over the rows to prevent memory race conditions when writing to the output matrix
    Threads.@threads for r in 2:(rows - 1)
        for c in 2:(cols - 1)
            # We skip the absolute smallest and largest scales because they don't have 
            # a scale "above" or "below" them to compare against mathematically.
            for s in 2:(num_scales - 1)
                center_val = cube[c, r, s]
                
                # Ignore noise and empty space
                if isnan(center_val) || center_val < threshold
                    continue
                end
                
                is_max = true
                # Check all 26 neighbors in the 3x3x3 space (X, Y, and Sigma)
                for ds in -1:1, dr in -1:1, dc in -1:1
                    if ds == 0 && dr == 0 && dc == 0; continue; end
                    
                    neighbor = cube[c + dc, r + dr, s + ds]
                    
                    if isnan(neighbor) || neighbor >= center_val
                        is_max = false
                        break
                    end
                end
                
                # If it survived the 26-neighbor gauntlet, it is a perfect mathematical blob
                if is_max
                    detected_radii[c, r] = radii[s]
                end
            end
        end
    end
    
    final_count = count(!isnan, detected_radii)
    println("Scale-Space processing complete. Found $final_count distinct multi-scale blobs.")
    
    return detected_radii
end

function export_geotiff(filepath::String, data::Matrix{Float64}, 
                        xmin::Float64, ymax::Float64, cell_size::Float64; 
                        epsg_code::Int=0)
    
    println("\n=========================================")
    println("   Exporting Geospatial Data (GeoTIFF)")
    println("=========================================")
    
    cols, rows = size(data)
    
    # In our matrices, row 1 is usually the minimum Y (South). 
    # GDAL expects row 1 to be the maximum Y (North). We must flip the matrix vertically.
    oriented_data = reverse(data, dims=2)
    
    # Create the GeoTIFF dataset
    ArchGDAL.create(filepath, driver=ArchGDAL.getdriver("GTiff"), 
                    width=cols, height=rows, nbands=1, dtype=Float64) do dataset
        
        # Write our 2D matrix into Band 1
        ArchGDAL.write!(dataset, oriented_data, 1)
        
        # Define the GeoTransform array:
        # [top_left_x, pixel_width, row_rotation, top_left_y, col_rotation, pixel_height]
        # Pixel height is negative because Y decreases as you move down the rows
        geotransform = [xmin, cell_size, 0.0, ymax, 0.0, -cell_size]
        ArchGDAL.setgeotransform!(dataset, geotransform)
        
        # Embed the spatial projection if an EPSG code is provided
        if epsg_code > 0
            ArchGDAL.setproj!(dataset, ArchGDAL.toWKT(ArchGDAL.importEPSG(epsg_code)))
        end
    end
    
    println("SUCCESS: Georeferenced file saved to $filepath")
end

function train_terrain_classifier(features::Vector{Matrix{Float64}}, labels::Matrix{Int}; n_trees=50)
    println("\n=========================================")
    println("   Machine Learning: Training Random Forest")
    println("=========================================")
    
    # Verify all feature layers are the same size
    cols, rows = size(features[1])
    num_features = length(features)
    
    # 1. Extract only the pixels where a human (or heuristic) has provided a label
    # A label of 0 means "Unknown/Unclassified". We ignore those during training.
    X_train = Float64[]
    Y_train = Int[]
    
    for r in 1:rows, c in 1:cols
        lbl = labels[c, r]
        if lbl > 0
            # Verify no NaNs exist in the features for this pixel
            valid = true
            for f in 1:num_features
                if isnan(features[f][c, r])
                    valid = false
                    break
                end
            end
            
            if valid
                push!(Y_train, lbl)
                for f in 1:num_features
                    push!(X_train, features[f][c, r])
                end
            end
        end
    end
    
    # Reshape X_train into a matrix (samples x features) for the ML model
    num_samples = length(Y_train)
    X_matrix = reshape(X_train, num_features, num_samples)'
    
    println("Training on $num_samples labeled pixels across $num_features terrain features...")
    
    # 2. Build the Random Forest
    # Parameters: features per split, number of trees, partial sampling
    model = build_forest(Y_train, X_matrix, -1, n_trees, 0.7, -1)
    
    println("Random Forest training complete.")
    return model
end

function predict_terrain(model, features::Vector{Matrix{Float64}})
    println("\n=========================================")
    println("   Machine Learning: Predicting Terrain")
    println("=========================================")
    
    cols, rows = size(features[1])
    num_features = length(features)
    prediction_map = fill(0, cols, rows)
    
    # We flatten the whole map to predict it in one massive batch
    println("Preparing full raster stack for prediction...")
    
    X_pred = Float64[]
    valid_indices = Tuple{Int, Int}[]
    
    for r in 1:rows, c in 1:cols
        valid = true
        for f in 1:num_features
            if isnan(features[f][c, r])
                valid = false
                break
            end
        end
        
        if valid
            push!(valid_indices, (c, r))
            for f in 1:num_features
                push!(X_pred, features[f][c, r])
            end
        end
    end
    
    num_predict = length(valid_indices)
    X_matrix = reshape(X_pred, num_features, num_predict)'
    
    println("Applying Random Forest to $num_predict valid pixels...")
    predictions = apply_forest(model, X_matrix)
    
    # Map the 1D prediction list back to the 2D spatial grid
    for i in 1:num_predict
        c, r = valid_indices[i]
        prediction_map[c, r] = predictions[i]
    end
    
    println("Prediction complete.")
    return prediction_map
end

function hough_transform(edges::Matrix{Float64}; theta_res=1.0)
    println("\n=========================================")
    println("   Computer Vision: Hough Transform")
    println("=========================================")
    
    cols, rows = size(edges)
    
    # The maximum possible distance (rho) is the diagonal of the entire map
    max_rho = ceil(Int, sqrt(cols^2 + rows^2))
    
    # Theta ranges from 0 to 180 degrees (in radians)
    thetas = deg2rad.(0:theta_res:179)
    num_thetas = length(thetas)
    
    # Rho can be negative depending on the angle, so we double the matrix size
    num_rhos = 2 * max_rho + 1
    
    # The Accumulator (Voting Grid)
    accumulator = zeros(Int, num_rhos, num_thetas)
    
    # Precompute trigonometry to keep the inner loop lightning fast
    cos_t = cos.(thetas)
    sin_t = sin.(thetas)
    
    p = Progress(rows, dt=0.2, desc="Casting Hough Votes... ", color=:blue)
    
    for r in 1:rows
        for c in 1:cols
            # Only cast votes if the pixel is part of a detected edge
            if edges[c, r] > 0.5 
                for t in 1:num_thetas
                    # The Math: Map the (X, Y) pixel to (Rho, Theta) space
                    rho = round(Int, c * cos_t[t] + r * sin_t[t])
                    
                    # Shift rho to be a positive matrix index
                    rho_idx = rho + max_rho + 1
                    
                    # Cast the vote!
                    accumulator[rho_idx, t] += 1
                end
            end
        end
        next!(p)
    end
    
    println("\nHough Transform voting complete. Max votes for a single line: $(maximum(accumulator))")
    return accumulator
end

function extract_hough_lines(accumulator::Matrix{Int}; vote_threshold=100, theta_res=1.0)
    println("\n=========================================")
    println("   Extracting Dominant Hough Lines")
    println("=========================================")
    
    num_rhos, num_thetas = size(accumulator)
    max_rho = (num_rhos - 1) ÷ 2
    thetas = deg2rad.(0:theta_res:179)
    
    lines = Tuple{Float64, Float64}[]
    
    # Scan the accumulator for local maxima that exceed our vote threshold
    for r in 2:(num_rhos - 1)
        for t in 2:(num_thetas - 1)
            votes = accumulator[r, t]
            
            if votes >= vote_threshold
                # Non-Maximum Suppression: Is this the absolute peak in the 3x3 neighborhood?
                is_peak = true
                for dr in -1:1, dt in -1:1
                    if dr == 0 && dt == 0; continue; end
                    if accumulator[r + dr, t + dt] > votes
                        is_peak = false
                        break
                    end
                end
                
                if is_peak
                    # Reverse the index math to get the physical Rho and Theta
                    physical_rho = Float64(r - max_rho - 1)
                    physical_theta = thetas[t]
                    push!(lines, (physical_rho, physical_theta))
                end
            end
        end
    end
    
    println("Extraction complete. Found $(length(lines)) dominant straight lines.")
    return lines
end

function draw_hough_lines(base_image_size::Tuple{Int, Int}, lines::Vector{Tuple{Float64, Float64}})
    cols, rows = base_image_size
    canvas = zeros(Float64, cols, rows)
    
    println("Drawing lines onto Cartesian canvas...")
    
    for (rho, theta) in lines
        cos_t = cos(theta)
        sin_t = sin(theta)
        
        # We need to calculate y = (rho - x*cos(theta)) / sin(theta)
        # If the line is perfectly vertical, sin(theta) is 0, so we calculate x instead
        if abs(sin_t) > 0.001
            for c in 1:cols
                r = round(Int, (rho - c * cos_t) / sin_t)
                if r >= 1 && r <= rows
                    # Draw the line with a thickness of 1 pixel
                    canvas[c, r] = 1.0
                end
            end
        else
            for r in 1:rows
                c = round(Int, (rho - r * sin_t) / cos_t)
                if c >= 1 && c <= cols
                    canvas[c, r] = 1.0
                end
            end
        end
    end
    
    return canvas
end

function extract_line_segments(edges::Matrix{Float64}, lines::Vector{Tuple{Float64, Float64}};
                               min_line_length=15.0, max_line_gap=5)
    println("\n=========================================")
    println("   Computer Vision: Finite Line Segments")
    println("=========================================")
    
    cols, rows = size(edges)
    segments = Tuple{Tuple{Int, Int}, Tuple{Int, Int}}[]
    
    for (rho, theta) in lines
        cos_t = cos(theta)
        sin_t = sin(theta)
        
        # 1. Mathematically calculate all pixels that belong to this infinite trajectory
        line_pixels = Tuple{Int, Int}[]
        
        if abs(sin_t) > 0.001
            for c in 1:cols
                r = round(Int, (rho - c * cos_t) / sin_t)
                if 1 <= r <= rows
                    push!(line_pixels, (c, r))
                end
            end
        else
            for r in 1:rows
                c = round(Int, (rho - r * sin_t) / cos_t)
                if 1 <= c <= cols
                    push!(line_pixels, (c, r))
                end
            end
        end
        
        # 2. Sort pixels geographically so we can walk them sequentially
        if abs(sin_t) > abs(cos_t)
            sort!(line_pixels, by = p -> p[1]) # Sort Left to Right
        else
            sort!(line_pixels, by = p -> p[2]) # Sort Top to Bottom
        end
        
        # 3. Walk the trajectory and extract solid, finite segments
        in_segment = false
        start_pt = (0, 0)
        end_pt = (0, 0)
        gap_count = 0
        
        for (c, r) in line_pixels
            # Check a 3x3 neighborhood to be forgiving with rasterization aliasing
            is_edge = false
            for dc in -1:1, dr in -1:1
                nc, nr = c + dc, r + dr
                if 1 <= nc <= cols && 1 <= nr <= rows && edges[nc, nr] > 0.5
                    is_edge = true
                    break
                end
            end
            
            if is_edge
                if !in_segment
                    in_segment = true
                    start_pt = (c, r)
                end
                end_pt = (c, r)
                gap_count = 0 # Reset gap counter
            elseif in_segment
                gap_count += 1
                # If the gap is too large, terminate the segment
                if gap_count > max_line_gap
                    dist = sqrt((end_pt[1] - start_pt[1])^2 + (end_pt[2] - start_pt[2])^2)
                    if dist >= min_line_length
                        push!(segments, (start_pt, end_pt))
                    end
                    in_segment = false
                    gap_count = 0
                end
            end
        end
        
        # Check if the line hit the edge of the map while still in a segment
        if in_segment
            dist = sqrt((end_pt[1] - start_pt[1])^2 + (end_pt[2] - start_pt[2])^2)
            if dist >= min_line_length
                push!(segments, (start_pt, end_pt))
            end
        end
    end
    
    println("Extraction complete. Mapped $(length(segments)) finite segments.")
    return segments
end

function draw_finite_segments(base_image_size::Tuple{Int, Int}, segments::Vector{Tuple{Tuple{Int, Int}, Tuple{Int, Int}}})
    cols, rows = base_image_size
    canvas = zeros(Float64, cols, rows)
    
    println("Drawing finite line segments onto canvas...")
    
    for ((x1, y1), (x2, y2)) in segments
        # Digital Differential Analyzer (DDA) to draw perfectly straight segments
        dx = x2 - x1
        dy = y2 - y1
        steps = max(abs(dx), abs(dy))
        
        if steps == 0
            canvas[x1, y1] = 1.0
            continue
        end
        
        x_inc = dx / steps
        y_inc = dy / steps
        
        x, y = Float64(x1), Float64(y1)
        for _ in 0:steps
            cx, cy = round(Int, x), round(Int, y)
            if 1 <= cx <= cols && 1 <= cy <= rows
                canvas[cx, cy] = 1.0
            end
            x += x_inc
            y += y_inc
        end
    end
    
    return canvas
end

function template_match_ncc(landscape::Matrix{Float64}, template::Matrix{Float64})
    println("\n=========================================")
    println("   Computer Vision: Normalized Cross-Correlation")
    println("=========================================")
    
    t_rows, t_cols = size(template)
    l_rows, l_cols = size(landscape)
    
    if t_rows > l_rows || t_cols > l_cols
        throw(ArgumentError("Template must be smaller than the landscape matrix."))
    end
    
    # Calculate the mean and variance of the template once
    valid_template_pixels = filter(!isnan, template)
    if isempty(valid_template_pixels)
        throw(ArgumentError("Template contains only NaNs."))
    end
    
    t_mean = sum(valid_template_pixels) / length(valid_template_pixels)
    t_diff = template .- t_mean
    t_sum_sq = 0.0
    for val in t_diff
        if !isnan(val)
            t_sum_sq += val^2
        end
    end
    
    # The output heatmap
    ncc_map = fill(NaN, l_rows, l_cols)
    
    half_r = t_rows ÷ 2
    half_c = t_cols ÷ 2
    
    p = Progress(l_rows - t_rows, dt=0.2, desc="Scanning for template... ", color=:magenta)
    
    # Slide the template across the landscape
    Threads.@threads for r in (1 + half_r):(l_rows - half_r - 1)
        for c in (1 + half_c):(l_cols - half_c - 1)
            
            # Extract the local neighborhood matching the template size
            window = view(landscape, (r - half_r):(r + half_r - (iseven(t_rows) ? 1 : 0)), 
                                     (c - half_c):(c + half_c - (iseven(t_cols) ? 1 : 0)))
            
            # Check for NaNs in the window
            valid_window = true
            w_sum = 0.0
            w_count = 0
            
            for i in eachindex(window)
                if isnan(window[i])
                    valid_window = false
                    break
                end
                w_sum += window[i]
                w_count += 1
            end
            
            if !valid_window
                continue
            end
            
            w_mean = w_sum / w_count
            
            # Compute cross-correlation
            numerator = 0.0
            w_sum_sq = 0.0
            
            for i in eachindex(window)
                if !isnan(template[i])
                    w_diff = window[i] - w_mean
                    numerator += t_diff[i] * w_diff
                    w_sum_sq += w_diff^2
                end
            end
            
            # Prevent divide-by-zero on perfectly flat terrain
            denominator = sqrt(t_sum_sq * w_sum_sq)
            if denominator > 1e-8
                ncc_map[r, c] = numerator / denominator
            else
                ncc_map[r, c] = 0.0
            end
        end
        next!(p)
    end
    
    println("\nTemplate matching complete.")
    return ncc_map
end

"""
    calculate_openness(dem::Matrix{Float64}; search_radius=10, num_dirs=16, cell_size=1.0)

Computes Topographic Openness (Yokoyama et al., 2002).
Returns two matrices: Positive Openness (highlights mounds/crests) and Negative Openness (highlights ditches/pits).
"""
function calculate_openness(dem::Matrix{Float64}; search_radius=10, num_dirs=16, cell_size=1.0)
    println("\n=========================================")
    println("   Archaeology: Topographic Openness")
    println("=========================================")
    
    cols, rows = size(dem)
    pos_openness = fill(NaN, cols, rows)
    neg_openness = fill(NaN, cols, rows)
    
    angles = range(0, 2pi, length=num_dirs + 1)[1:end-1]
    dx = cos.(angles)
    dy = sin.(angles)
    
    p = Progress(rows - 2, dt=0.2, desc="Casting Openness Rays... ", color=:cyan)
    
    Threads.@threads for r in 2:(rows-1)
        for c in 2:(cols-1)
            z_center = dem[c, r]
            if isnan(z_center); continue; end
            
            sum_pos = 0.0
            sum_neg = 0.0
            
            for d in 1:num_dirs
                # Initialize with -90 degrees (looking straight down/up)
                max_angle_above = -90.0 
                max_angle_below = -90.0
                
                for step in 1:search_radius
                    nc = round(Int, c + step * dx[d])
                    nr = round(Int, r + step * dy[d])
                    
                    if nc < 1 || nc > cols || nr < 1 || nr > rows
                        break
                    end
                    
                    z_target = dem[nc, nr]
                    if isnan(z_target); continue; end
                    
                    dist = step * cell_size
                    dz = z_target - z_center
                    
                    # Angle above horizontal (for Positive Openness)
                    angle_above = atand(dz / dist)
                    if angle_above > max_angle_above
                        max_angle_above = angle_above
                    end
                    
                    # Angle below horizontal (for Negative Openness)
                    angle_below = atand(-dz / dist)
                    if angle_below > max_angle_below
                        max_angle_below = angle_below
                    end
                end
                
                # Yokoyama's formula: Angle from Zenith (Positive) and Nadir (Negative)
                sum_pos += (90.0 - max_angle_above)
                sum_neg += (90.0 - max_angle_below)
            end
            
            pos_openness[c, r] = sum_pos / num_dirs
            neg_openness[c, r] = sum_neg / num_dirs
        end
        next!(p)
    end
    
    println("\nTopographic Openness computation complete.")
    return pos_openness, neg_openness
end

"""
    extract_archaeological_features(dem::Matrix{Float64}; cell_size=1.0)

Synthesizes multiple terrain indices to automatically classify microtopography into 
distinct archaeological features.
Returns a classified Int matrix: 0 (Background), 1 (Mound), 2 (Ditch), 3 (Embankment).
"""
function extract_archaeological_features(dem::Matrix{Float64}; cell_size=1.0)
    println("\n=========================================")
    println("   Archaeology: Feature Extraction Synthesis")
    println("=========================================")
    
    cols, rows = size(dem)
    classified_map = fill(0, cols, rows)
    
    # 1. Generate the foundational metrics
    println("Generating base topological metrics...")
    lrm = calculate_lrm(dem; smoothing_radius=10)
    pos_openness, neg_openness = calculate_openness(dem; search_radius=10, cell_size=cell_size)
    
    # Generate structural detectors
    edges = detect_linear_features(lrm; threshold_percentile=0.90)
    blobs = detect_circular_features_log(dem; target_radius=4.0, cell_size=cell_size)
    
    println("Classifying topological signatures...")
    
    # Calculate dynamic thresholds based on the data's own statistics
    valid_lrm = filter(!isnan, lrm)
    lrm_std = std(valid_lrm)
    
    p = Progress(rows, dt=0.2, desc="Extracting Features... ", color=:green)
    
    Threads.@threads for r in 1:rows
        for c in 1:cols
            if isnan(dem[c, r])
                continue
            end
            
            z_lrm = lrm[c, r]
            p_open = pos_openness[c, r]
            n_open = neg_openness[c, r]
            is_edge = edges[c, r] > 0.5
            is_blob = blobs[c, r] > 0.05 # Tunable response threshold
            
            # Feature 1: MOUNDS (Positive relief, highly convex, circular)
            if z_lrm > (lrm_std * 0.5) && p_open > 80.0 && is_blob
                classified_map[c, r] = 1
                
            # Feature 2: DITCHES (Negative relief, highly concave, linear)
            elseif z_lrm < -(lrm_std * 0.5) && n_open > 80.0 && is_edge
                classified_map[c, r] = 2
                
            # Feature 3: EMBANKMENTS (Positive relief, highly convex, linear)
            elseif z_lrm > (lrm_std * 0.5) && p_open > 80.0 && is_edge
                # Ensure we don't overwrite a mound with an embankment if they overlap
                if classified_map[c, r] != 1 
                    classified_map[c, r] = 3
                end
            end
        end
        next!(p)
    end
    
    mounds = count(==(1), classified_map)
    ditches = count(==(2), classified_map)
    banks = count(==(3), classified_map)
    
    println("\nFeature Extraction Complete:")
    println("  -> Mounds Detected:      $mounds pixels")
    println("  -> Ditches Detected:     $ditches pixels")
    println("  -> Embankments Detected: $banks pixels")
    
    return classified_map
end

"""
    frangi_vesselness_2d(dem::Matrix{Float64}; beta::Float64=0.5, c::Float64=15.0)

Computes the Hessian-based Frangi Vesselness filter to highlight continuous, 
winding tubular structures (ancient paths, hollow ways, canals).
"""
function frangi_vesselness_2d(dem::Matrix{Float64}; beta::Float64=0.5, c::Float64=15.0)
    println("Computing Hessian Frangi Filter (Vesselness)...")
    cols, rows = size(dem)
    vesselness = fill(NaN, cols, rows)
    
    @showprogress for r in 2:(rows-1)
        for c in 2:(cols-1)
            if isnan(dem[c, r])
                continue
            end
            
            # Central finite differences for second-order derivatives (Hessian Matrix)
            # Dxx, Dyy, Dxy
            dxx = dem[c+1, r] - 2*dem[c, r] + dem[c-1, r]
            dyy = dem[c, r+1] - 2*dem[c, r] + dem[c, r-1]
            dxy = (dem[c+1, r+1] - dem[c-1, r+1] - dem[c+1, r-1] + dem[c-1, r-1]) / 4.0
            
            # Skip if derivatives cross NaN boundaries
            if isnan(dxx) || isnan(dyy) || isnan(dxy)
                continue
            end
            
            # Eigenvalues of the 2x2 Hessian Matrix
            trace_H = dxx + dyy
            det_H = dxx * dyy - dxy^2
            
            gap = sqrt(max(0.0, trace_H^2 / 4.0 - det_H))
            eig1 = trace_H / 2.0 + gap
            eig2 = trace_H / 2.0 - gap
            
            # Sort by absolute magnitude: |lambda_1| <= |lambda_2|
            if abs(eig1) > abs(eig2)
                eig1, eig2 = eig2, eig1
            end
            
            # We are looking for dark, sunken tubular structures (ditches).
            # If eig2 > 0, the structure is convex (a ridge, not a ditch).
            if eig2 > 0 
                vesselness[c, r] = 0.0
                continue
            end
            
            # Frangi mathematical components
            R_b = abs(eig1) / max(abs(eig2), 1e-8) # Blobness measure
            S = sqrt(eig1^2 + eig2^2)              # Structureness measure
            
            # Frangi equation
            v = exp(-(R_b^2) / (2 * beta^2)) * (1.0 - exp(-(S^2) / (2 * c^2)))
            vesselness[c, r] = v
        end
    end
    return vesselness
end

# =====================================================================
# Isotropic Local Fractal Dimension (Rotation-Invariant)
# =====================================================================

"""
    calculate_fractal_dimension_semivariance(dem::Matrix{Float64}; radius_pixels::Int=5)

Calculates the rotation-invariant Local Fractal Dimension (LFD) using the 
isotropic Semivariogram method. Returns a matrix where values typically 
range from 2.0 (perfectly smooth/artificial) to 3.0 (highly chaotic/rough).
"""
function calculate_fractal_dimension_semivariance(dem::Matrix{Float64}; radius_pixels::Int=5)
    println("Computing Isotropic Fractal Dimension (Semivariogram Method)...")
    cols, rows = size(dem)
    lfd = fill(NaN, cols, rows)
    
    # We need at least 3 points to draw a reliable regression line
    if radius_pixels < 3
        error("Radius must be at least 3 pixels to compute logarithmic slope.")
    end
    
    @showprogress for r in 1:rows
        for c in 1:cols
            z_0 = dem[c, r]
            if isnan(z_0)
                continue
            end
            
            # Arrays to hold our bin sums and counts
            sum_dz2 = zeros(Float64, radius_pixels)
            counts  = zeros(Int, radius_pixels)
            
            min_c = max(1, c - radius_pixels)
            max_c = min(cols, c + radius_pixels)
            min_r = max(1, r - radius_pixels)
            max_r = min(rows, r + radius_pixels)
            
            # 1. Calculate radial differences
            for nr in min_r:max_r
                for nc in min_c:max_c
                    if nc == c && nr == r
                        continue
                    end
                    
                    z_n = dem[nc, nr]
                    if isnan(z_n)
                        continue
                    end
                    
                    # Euclidean distance from center pixel
                    dist = sqrt((nc - c)^2 + (nr - r)^2)
                    bin = round(Int, dist)
                    
                    # Only calculate up to the requested radius limit
                    if 1 <= bin <= radius_pixels
                        sum_dz2[bin] += (z_0 - z_n)^2
                        counts[bin] += 1
                    end
                end
            end
            
            # 2. Prepare log-log regression data
            sum_x = 0.0
            sum_y = 0.0
            sum_xy = 0.0
            sum_xx = 0.0
            n_valid = 0
            
            for h in 1:radius_pixels
                if counts[h] > 0
                    # Standard Semivariance formula: γ(h) = (1/2N) * Σ(Δz²)
                    gamma_h = sum_dz2[h] / (2.0 * counts[h])
                    
                    # Logarithms cannot handle zero or negative variance
                    if gamma_h > 0.0
                        log_h = log(Float64(h))
                        log_gamma = log(gamma_h)
                        
                        sum_x += log_h
                        sum_y += log_gamma
                        sum_xy += log_h * log_gamma
                        sum_xx += log_h^2
                        n_valid += 1
                    end
                end
            end
            
            # 3. Calculate Linear Regression Slope (m)
            if n_valid >= 3
                denominator = (n_valid * sum_xx) - (sum_x)^2
                if denominator != 0.0
                    m = ((n_valid * sum_xy) - (sum_x * sum_y)) / denominator
                    
                    # Fractal Dimension Math
                    D = 3.0 - (m / 2.0)
                    
                    # Clamp values to physical Euclidean/Fractal bounds
                    lfd[c, r] = clamp(D, 2.0, 3.0)
                end
            end
        end
    end
    
    return lfd
end

# =====================================================================
# Viewshed & Line-of-Sight Analysis
# =====================================================================

"""
    calculate_viewshed(dem::Matrix{Float64}, obs_c::Int, obs_r::Int; obs_height::Float64=2.0, target_height::Float64=0.0)

Calculates a 360-degree viewshed from a specific observer pixel `(obs_c, obs_r)`.
Returns a matrix of `1.0` (Visible) and `0.0` (Obstructed). `NaN` remains `NaN`.
Uses the 3D Bresenham raycasting algorithm.
"""
function calculate_viewshed(dem::Matrix{Float64}, obs_c::Int, obs_r::Int; obs_height::Float64=2.0, target_height::Float64=0.0)
    println("Raycasting 3D Viewshed from pixel ($obs_c, $obs_r)...")
    cols, rows = size(dem)
    viewshed = fill(NaN, cols, rows)
    
    if obs_c < 1 || obs_c > cols || obs_r < 1 || obs_r > rows
        error("Observer coordinates are outside the DEM bounds.")
    end
    
    z_obs_ground = dem[obs_c, obs_r]
    if isnan(z_obs_ground)
        error("Observer is standing on a NaN pixel. Move the observer.")
    end
    
    # True elevation of the observer's eyes
    z_obs_eye = z_obs_ground + obs_height
    
    @showprogress for target_r in 1:rows
        for target_c in 1:cols
            z_target_ground = dem[target_c, target_r]
            
            if isnan(z_target_ground) || (target_c == obs_c && target_r == obs_r)
                viewshed[target_c, target_r] = isnan(z_target_ground) ? NaN : 1.0
                continue
            end
            
            z_target = z_target_ground + target_height
            
            # 2D Bresenham's Line Algorithm
            x0, y0 = obs_c, obs_r
            x1, y1 = target_c, target_r
            
            dx = abs(x1 - x0)
            dy = abs(y1 - y0)
            sx = x0 < x1 ? 1 : -1
            sy = y0 < y1 ? 1 : -1
            err = dx - dy
            
            total_dist = sqrt((x1 - x0)^2 + (y1 - y0)^2)
            is_visible = true
            
            # Walk the ray from observer to target
            while true
                # Stop if we reached the target pixel
                if x0 == x1 && y0 == y1
                    break
                end
                
                # Skip the observer's starting pixel
                if !(x0 == obs_c && y0 == obs_r)
                    z_terrain = dem[x0, y0]
                    
                    if !isnan(z_terrain)
                        # Calculate the height of the Line-of-Sight ray at this exact step
                        step_dist = sqrt((x0 - obs_c)^2 + (y0 - obs_r)^2)
                        z_los = z_obs_eye + (z_target - z_obs_eye) * (step_dist / total_dist)
                        
                        # If the terrain pierces the laser beam, the target is blocked
                        if z_terrain > z_los
                            is_visible = false
                            break
                        end
                    end
                end
                
                e2 = 2 * err
                if e2 > -dy
                    err -= dy
                    x0 += sx
                end
                if e2 < dx
                    err += dx
                    y0 += sy
                end
            end
            
            viewshed[target_c, target_r] = is_visible ? 1.0 : 0.0
        end
    end
    
    return viewshed
end

# =====================================================================
# Advanced Ray-Tracing & Visibility Analysis
# =====================================================================

"""
    calculate_solar_insolation(dem::Matrix{Float64}, sun_positions::Vector{Tuple{Float64, Float64}}; cell_size::Float64=1.0)

Simulates the sun's thermal energy across the landscape. 
Accepts a vector of sun positions as tuples of `(azimuth, altitude)` in radians.
Returns a matrix from 0.0 (perpetual shadow) to 1.0 (constant sunlight).
"""
function calculate_solar_insolation(dem::Matrix{Float64}, sun_positions::Vector{Tuple{Float64, Float64}}; cell_size::Float64=1.0)
    println("Simulating Solar Insolation for $(length(sun_positions)) sun positions...")
    cols, rows = size(dem)
    insolation = fill(NaN, cols, rows)
    
    # Pre-calculate rays for the sun positions (which are essentially infinitely far away)
    # We filter out any positions where the sun is below the horizon (altitude <= 0)
    valid_suns = filter(pos -> pos[2] > 0, sun_positions)
    num_suns = length(valid_suns)
    
    if num_suns == 0
        error("All provided sun positions are below the horizon.")
    end

    dxs = [cos(pos[1]) for pos in valid_suns]
    dys = [sin(pos[1]) for pos in valid_suns]
    tan_alts = [tan(pos[2]) for pos in valid_suns]
    
    p = Progress(rows - 2, dt=0.2, desc="Casting Solar Rays... ", color=:yellow)
    
    Threads.@threads for r in 2:(rows-1)
        for c in 2:(cols-1)
            z_center = dem[c, r]
            if isnan(z_center)
                continue
            end
            
            hits = 0
            
            # Check each valid sun position
            for s in 1:num_suns
                dx = dxs[s]
                dy = dys[s]
                tan_alt = tan_alts[s]
                
                step = 1
                blocked = false
                
                # Raycast towards the sun until we hit the map edge or hit terrain
                while true
                    nc = round(Int, c + step * dx)
                    nr = round(Int, r + step * dy)
                    
                    if nc < 1 || nc > cols || nr < 1 || nr > rows
                        break # Reached the edge of the map, sun is visible
                    end
                    
                    z_target = dem[nc, nr]
                    if !isnan(z_target)
                        dz = z_target - z_center
                        
                        # If the terrain is higher than the angle of the sun, it casts a shadow
                        if dz > 0 && (dz / (step * cell_size)) > tan_alt
                            blocked = true
                            break
                        end
                    end
                    step += 1
                end
                
                if !blocked
                    hits += 1
                end
            end
            
            insolation[c, r] = hits / num_suns
        end
        next!(p)
    end
    
    return insolation
end

"""
    archaeo_horizon_mask(dem::Matrix{Float64}, obs_c::Int, obs_r::Int; num_dirs::Int=360, cell_size::Float64=1.0)

Calculates the exact maximum horizon angle for a full 360 degrees around a specific monument point.
Returns a vector of angles (in degrees) representing the exact topological skyline.
"""
function archaeo_horizon_mask(dem::Matrix{Float64}, obs_c::Int, obs_r::Int; num_dirs::Int=360, cell_size::Float64=1.0)
    println("Generating 360-degree Horizon Mask for monument at ($obs_c, $obs_r)...")
    cols, rows = size(dem)
    
    if obs_c < 1 || obs_c > cols || obs_r < 1 || obs_r > rows
        error("Monument coordinates are outside the DEM bounds.")
    end
    
    z_center = dem[obs_c, obs_r]
    if isnan(z_center)
        error("Monument is located on a NaN pixel.")
    end
    
    horizon_mask = zeros(Float64, num_dirs)
    angles = range(0, 2pi, length=num_dirs + 1)[1:end-1]
    
    for d in 1:num_dirs
        dx = cos(angles[d])
        dy = sin(angles[d])
        max_tan_gamma = 0.0
        step = 1
        
        while true
            nc = round(Int, obs_c + step * dx)
            nr = round(Int, obs_r + step * dy)
            
            if nc < 1 || nc > cols || nr < 1 || nr > rows
                break
            end
            
            z_target = dem[nc, nr]
            if !isnan(z_target)
                dz = z_target - z_center
                if dz > 0
                    tan_gamma = dz / (step * cell_size)
                    if tan_gamma > max_tan_gamma
                        max_tan_gamma = tan_gamma
                    end
                end
            end
            step += 1
        end
        
        # Convert the maximum tangent to degrees
        horizon_mask[d] = rad2deg(atan(max_tan_gamma))
    end
    
    return horizon_mask
end

"""
    intervisibility_network(dem::Matrix{Float64}, points::Vector{Tuple{Int, Int}}; obs_height::Float64=2.0)

Generates an Adjacency Matrix calculating the line-of-sight between an array of specific coordinates.
Returns an N x N matrix A where A_{i,j} = 1 if point i can see point j, else 0.
"""
function intervisibility_network(dem::Matrix{Float64}, points::Vector{Tuple{Int, Int}}; obs_height::Float64=2.0)
    num_points = length(points)
    println("Calculating Intervisibility Network between $num_points locations...")
    
    # Initialize a symmetric Adjacency Matrix
    A = zeros(Int, num_points, num_points)
    cols, rows = size(dem)
    
    for i in 1:num_points
        for j in (i+1):num_points
            x0, y0 = points[i]
            x1, y1 = points[j]
            
            # Validate bounds
            if !(1 <= x0 <= cols && 1 <= y0 <= rows && 1 <= x1 <= cols && 1 <= y1 <= rows)
                continue
            end
            
            z0_ground = dem[x0, y0]
            z1_ground = dem[x1, y1]
            
            if isnan(z0_ground) || isnan(z1_ground)
                continue
            end
            
            z0_eye = z0_ground + obs_height
            z1_eye = z1_ground + obs_height
            
            # 3D Bresenham's Line Algorithm between point i and point j
            dx = abs(x1 - x0)
            dy = abs(y1 - y0)
            sx = x0 < x1 ? 1 : -1
            sy = y0 < y1 ? 1 : -1
            err = dx - dy
            
            total_dist = sqrt((x1 - x0)^2 + (y1 - y0)^2)
            is_visible = true
            
            cx, cy = x0, y0
            
            while true
                if cx == x1 && cy == y1
                    break
                end
                
                if !(cx == x0 && cy == y0)
                    z_terrain = dem[cx, cy]
                    if !isnan(z_terrain)
                        step_dist = sqrt((cx - x0)^2 + (cy - y0)^2)
                        z_los = z0_eye + (z1_eye - z0_eye) * (step_dist / total_dist)
                        
                        if z_terrain > z_los
                            is_visible = false
                            break
                        end
                    end
                end
                
                e2 = 2 * err
                if e2 > -dy
                    err -= dy
                    cx += sx
                end
                if e2 < dx
                    err += dx
                    cy += sy
                end
            end
            
            # The matrix is symmetric (if i can see j, j can see i)
            if is_visible
                A[i, j] = 1
                A[j, i] = 1
            end
        end
    end
    
    return A
end

# =====================================================================
# Archaeoacoustics (Sound Propagation & Echo Mapping)
# =====================================================================

"""
    detect_echo_surfaces(dem::Matrix{Float64}, source_c::Int, source_r::Int; num_rays::Int=3600, cell_size::Float64=1.0, speed_of_sound::Float64=343.0)

Fires acoustic rays radially from a sound source. When a ray strikes a 
steep vertical surface (acting as an acoustic reflector), it calculates the 
time delay of the echo returning to the speaker.

Returns a matrix where values represent the echo delay time (in seconds). 
`NaN` indicates areas that either absorbed the sound or cast no distinct echo.
"""
function detect_echo_surfaces(dem::Matrix{Float64}, source_c::Int, source_r::Int; num_rays::Int=3600, cell_size::Float64=1.0, speed_of_sound::Float64=343.0)
    println("Tracing Acoustic Reflections from coordinate ($source_c, $source_r)...")
    cols, rows = size(dem)
    
    if source_c < 1 || source_c > cols || source_r < 1 || source_r > rows
        error("Sound source is outside the DEM bounds.")
    end
    
    z_source = dem[source_c, source_r]
    if isnan(z_source)
        error("Sound source is located on a NaN void.")
    end
    
    echo_map = fill(NaN, cols, rows)
    angles = range(0, 2pi, length=num_rays + 1)[1:end-1]
    
    # Pre-calculate ray direction vectors
    dxs = cos.(angles)
    dys = sin.(angles)
    
    # A wall must have a sudden vertical jump to act as a mirror for sound
    # We define an acoustic reflector as a slope greater than 60 degrees
    reflector_threshold = tan(deg2rad(60.0)) 
    
    p = Progress(num_rays, dt=0.2, desc="Firing Sound Rays... ", color=:blue)
    
    Threads.@threads for d in 1:num_rays
        dx = dxs[d]
        dy = dys[d]
        
        step = 1
        previous_z = z_source
        
        while true
            nc = round(Int, source_c + step * dx)
            nr = round(Int, source_r + step * dy)
            
            # If the sound wave escapes the map, it is lost to the open air
            if nc < 1 || nc > cols || nr < 1 || nr > rows
                break
            end
            
            z_target = dem[nc, nr]
            
            if !isnan(z_target)
                dz = z_target - previous_z
                
                # Check if the terrain suddenly spikes upwards (hitting a wall)
                if dz > 0 
                    slope = dz / cell_size
                    
                    if slope > reflector_threshold
                        # The sound hit a wall! Calculate the physical distance
                        distance = step * cell_size
                        
                        # Calculate the round-trip echo time
                        time_delay = (2.0 * distance) / speed_of_sound
                        
                        # Psychoacoustics: Humans only perceive distinct echoes > 0.05s
                        # Anything faster just muddies the original sound (reverberation)
                        if time_delay >= 0.05
                            # Mark the wall with the echo delay time
                            echo_map[nc, nr] = time_delay
                        end
                        
                        # Sound wave reflects/absorbs. Terminate this specific ray path.
                        break
                    end
                end
                previous_z = z_target
            end
            
            step += 1
        end
        next!(p)
    end
    
    return echo_map
end

# =====================================================================
# Agent-Based Pathfinding: Ant Colony Optimization
# =====================================================================

"""
    aco_pathfinder(dem::Matrix{Float64}, start_pos::Tuple{Int,Int}, target_pos::Tuple{Int,Int};
                   num_ants::Int=50, iterations::Int=100, 
                   alpha::Float64=1.0, beta::Float64=3.0, rho::Float64=0.1)

Runs an Ant Colony Optimization algorithm to find an optimal organic path across terrain.
- `alpha`: Influence of the pheromone trail.
- `beta`: Influence of the terrain heuristic (slope/distance).
- `rho`: Pheromone evaporation rate (0.0 to 1.0).
"""
function aco_pathfinder(dem::Matrix{Float64}, start_pos::Tuple{Int,Int}, target_pos::Tuple{Int,Int};
                        num_ants::Int=50, iterations::Int=100, 
                        alpha::Float64=1.0, beta::Float64=3.0, rho::Float64=0.1)
    
    println("Initializing Ant Colony... Deploying $num_ants ants for $iterations iterations.")
    cols, rows = size(dem)
    
    # Initialize the pheromone matrix uniformly
    pheromones = ones(Float64, cols, rows)
    
    # 8-way directional movement (dx, dy)
    directions = [(0,1), (1,1), (1,0), (1,-1), (0,-1), (-1,-1), (-1,0), (-1,1)]
    
    best_path_overall = Vector{Tuple{Int,Int}}()
    best_cost_overall = Inf
    
    @showprogress for iter in 1:iterations
        paths = Vector{Vector{Tuple{Int,Int}}}()
        path_costs = Vector{Float64}()
        
        # 1. Ants explore the map
        for a in 1:num_ants
            current_pos = start_pos
            path = [current_pos]
            cost = 0.0
            reached_target = false
            
            # Prevent infinite loops with a max step limit
            max_steps = 2000 
            
            for step in 1:max_steps
                if current_pos == target_pos
                    reached_target = true
                    break
                end
                
                c, r = current_pos
                z_current = dem[c, r]
                
                # Evaluate neighbors
                probabilities = Float64[]
                valid_neighbors = Tuple{Int,Int}[]
                
                for (dx, dy) in directions
                    nc, nr = c + dx, r + dy
                    
                    if 1 <= nc <= cols && 1 <= nr <= rows && !isnan(dem[nc, nr]) && (nc, nr) ∉ path
                        z_next = dem[nc, nr]
                        
                        # Heuristic (eta): Prefer flat ground and moving closer to the target
                        dz = abs(z_next - z_current)
                        dist_to_target = sqrt((target_pos[1] - nc)^2 + (target_pos[2] - nr)^2)
                        
                        # High heuristic = highly desirable step
                        eta = 1.0 / (1.0 + dz + (dist_to_target * 0.1))
                        
                        # Pheromone (tau)
                        tau = pheromones[nc, nr]
                        
                        # ACO Transition Probability Formula: (tau^alpha) * (eta^beta)
                        prob = (tau^alpha) * (eta^beta)
                        
                        push!(probabilities, prob)
                        push!(valid_neighbors, (nc, nr))
                    end
                end
                
                # If stuck in a dead end, kill the ant
                if isempty(probabilities)
                    break
                end
                
                # Normalize probabilities
                sum_prob = sum(probabilities)
                probabilities ./= sum_prob
                
                # Roulette Wheel Selection
                rand_val = rand()
                cumulative = 0.0
                chosen_idx = length(valid_neighbors)
                
                for i in 1:length(probabilities)
                    cumulative += probabilities[i]
                    if rand_val <= cumulative
                        chosen_idx = i
                        break
                    end
                end
                
                next_pos = valid_neighbors[chosen_idx]
                push!(path, next_pos)
                
                # Track physical cost (distance + elevation change)
                cost += sqrt((next_pos[1]-c)^2 + (next_pos[2]-r)^2) + abs(dem[next_pos[1], next_pos[2]] - z_current)
                current_pos = next_pos
            end
            
            if reached_target
                push!(paths, path)
                push!(path_costs, cost)
                
                if cost < best_cost_overall
                    best_cost_overall = cost
                    best_path_overall = copy(path)
                end
            end
        end
        
        # 2. Global Pheromone Evaporation
        pheromones .*= (1.0 - rho)
        
        # 3. Pheromone Deposit by successful ants
        for i in 1:length(paths)
            deposit_amount = 100.0 / path_costs[i] # Better paths leave more scent
            for (c, r) in paths[i]
                pheromones[c, r] += deposit_amount
            end
        end
    end
    
    println("ACO complete. Best path cost: $best_cost_overall")
    return best_path_overall, pheromones
end

# =====================================================================
# Object Detection: 3D Morphological Template Matching
# =====================================================================

"""
    create_pyramid_template(; base_size::Int=30, height::Float64=15.0, steps::Int=4)

Procedurally generates a 3D matrix representing a stepped pyramid.
- `base_size`: The width of the pyramid base in pixels.
- `height`: The total elevation of the pyramid.
- `steps`: The number of distinct terraces/steps.
"""
function create_pyramid_template(; base_size::Int=30, height::Float64=15.0, steps::Int=4)
    template = zeros(Float64, base_size, base_size)
    center = base_size / 2.0
    step_height = height / steps
    
    for r in 1:base_size
        for c in 1:base_size
            # Calculate Chebyshev distance (square distance) from center
            dist = max(abs(c - center), abs(r - center))
            
            # Normalize distance from 0 (center) to 1 (edge)
            norm_dist = dist / (base_size / 2.0)
            
            if norm_dist <= 1.0
                # Discretize into distinct steps
                current_step = steps - floor(Int, norm_dist * steps)
                template[c, r] = current_step * step_height
            end
        end
    end
    
    return template
end

"""
    match_topographic_template(dem::Matrix{Float64}, template::Matrix{Float64}; threshold::Float64=0.8)

Slides a 3D template across the DEM and computes the Normalized Cross-Correlation (NCC).
Returns a matrix of match coefficients. Values closer to 1.0 indicate a perfect geometric match.
"""
function match_topographic_template(dem::Matrix{Float64}, template::Matrix{Float64}; threshold::Float64=0.8)
    println("Running 3D Template Matching (Normalized Cross-Correlation)...")
    
    cols, rows = size(dem)
    t_cols, t_rows = size(template)
    
    # Pre-compute template statistics
    t_mean = mean(template)
    t_diff = template .- t_mean
    t_sum_sq = sum(t_diff .^ 2)
    
    match_map = fill(NaN, cols, rows)
    
    # Calculate offset to center the template on the target pixel
    half_c = div(t_cols, 2)
    half_r = div(t_rows, 2)
    
    p = Progress(rows - t_rows, dt=0.2, desc="Scanning for geometry... ", color=:green)
    
    Threads.@threads for r in (half_r + 1):(rows - half_r)
        for c in (half_c + 1):(cols - half_c)
            # Extract the local terrain window
            window = dem[c-half_c : c+half_c, r-half_r : r+half_r]
            
            # If the window contains holes (NaNs), skip the calculation
            if any(isnan, window)
                continue
            end
            
            # Compute local window statistics
            w_mean = mean(window)
            w_diff = window .- w_mean
            w_sum_sq = sum(w_diff .^ 2)
            
            if w_sum_sq == 0.0
                continue # The terrain is mathematically perfectly flat, avoid division by zero
            end
            
            # Calculate NCC
            numerator = sum(t_diff .* w_diff)
            denominator = sqrt(t_sum_sq * w_sum_sq)
            
            ncc = numerator / denominator
            
            # Only record highly confident matches to save memory/visualization clutter
            if ncc >= threshold
                match_map[c, r] = ncc
            end
        end
        next!(p)
    end
    
    return match_map
end

end
