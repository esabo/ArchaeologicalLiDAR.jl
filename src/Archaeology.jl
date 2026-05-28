module Archaeology

export generate_dem_idw, calculate_lrm, generate_hillshade, detect_linear_features, calculate_sky_view_factor,
    detect_circular_features_log, detect_features_scale_space, export_geotiff, train_terrain_classifier,
    predict_terrain, hough_transform, extract_hough_lines, draw_hough_lines, extract_line_segments,
    draw_finite_segments

using NearestNeighbors
using Base.Threads
using ProgressMeter
using ArchGDAL
using DecisionTree

function generate_dem_idw(x::Vector{Float64}, y::Vector{Float64}, z::Vector{Float64}; 
                          resolution=1.0, radius=5.0, power=2.0)
    
    println("\n=========================================")
    println("   DEM Generation: Inverse Distance Weighting")
    println("=========================================")
    
    xmin, xmax = minimum(x), maximum(x)
    ymin, ymax = minimum(y), maximum(y)
    
    cols = floor(Int, (xmax - xmin) / resolution) + 1
    rows = floor(Int, (ymax - ymin) / resolution) + 1
    
    # Initialize DEM grid with NaNs (Not a Number) for empty areas
    dem = fill(NaN, cols, rows)
    
    println("Building 2D K-D Tree for $(length(x)) ground points...")
    pts = hcat(x, y)'
    tree = KDTree(pts)
    
    # Calculate the physical coordinates of the center of each pixel
    x_centers = [xmin + (c - 0.5) * resolution for c in 1:cols]
    y_centers = [ymin + (r - 0.5) * resolution for r in 1:rows]
    
    p = Progress(rows, dt=0.2, desc="Interpolating DEM... ", color=:cyan)
    
    # Distribute the grid row calculations across all CPU cores
    Threads.@threads for r in 1:rows
        cy = y_centers[r]
        for c in 1:cols
            cx = x_centers[c]
            
            # Find all ground points within the search radius of this pixel
            idxs = inrange(tree, [cx, cy], radius)
            
            if !isempty(idxs)
                weight_sum = 0.0
                z_sum = 0.0
                exact_match = false
                
                for idx in idxs
                    px, py, pz = x[idx], y[idx], z[idx]
                    dist = sqrt((cx - px)^2 + (cy - py)^2)
                    
                    # If a point falls exactly in the center, avoid dividing by zero
                    if dist < 1e-6
                        dem[c, r] = pz
                        exact_match = true
                        break
                    end
                    
                    # Apply the IDW math
                    w = 1.0 / (dist^power)
                    weight_sum += w
                    z_sum += w * pz
                end
                
                if !exact_match
                    dem[c, r] = z_sum / weight_sum
                end
            end
        end
        next!(p) # Thread-safe progress bar update
    end
    
    println("\nDEM generated successfully: $cols x $rows grid.")
    
    return dem, xmin, ymin, resolution
end

function calculate_lrm(dem::Matrix{Float64}; smoothing_radius::Int=5)
    println("\n=========================================")
    println("   Computing Local Relief Model (LRM)")
    println("=========================================")
    
    cols, rows = size(dem)
    lrm = fill(NaN, cols, rows)
    
    p = Progress(rows, dt=0.2, desc="Applying High-Pass Filter... ", color=:yellow)
    
    # Multithread the sliding window across the grid
    Threads.@threads for r in 1:rows
        for c in 1:cols
            # If there is no data here, skip it
            if isnan(dem[c, r])
                continue
            end
            
            # Define the boundaries of the smoothing window, ensuring we don't fall off the grid
            c_start = max(1, c - smoothing_radius)
            c_end   = min(cols, c + smoothing_radius)
            r_start = max(1, r - smoothing_radius)
            r_end   = min(rows, r + smoothing_radius)
            
            sum_z = 0.0
            count = 0
            
            # Calculate the local average (the Macro Topography)
            for wr in r_start:r_end
                for wc in c_start:c_end
                    val = dem[wc, wr]
                    if !isnan(val)
                        sum_z += val
                        count += 1
                    end
                end
            end
            
            if count > 0
                macro_elevation = sum_z / count
                # The Math: Micro Topography = Original - Macro
                lrm[c, r] = dem[c, r] - macro_elevation
            end
        end
        next!(p) # Safely update progress bar
    end
    
    println("\nLRM computation complete.")
    return lrm
end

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

end
