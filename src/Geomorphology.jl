module Geomorphology

export generate_dem_idw, calculate_lrm, calculate_d8_flow, calculate_dinfinity_flow, fill_depressions,
       calculate_slrm, calculate_msrm, calculate_tpi, calculate_local_dominance, highpass_filter_fft,
       poisson_hole_fill, invert_canopy_lai, macro_gradient_detrend

using NearestNeighbors # Required for the KDTree in generate_dem_idw
using FFTW             # Required for highpass_filter_fft
using Statistics       # Required for mean/std in macro_gradient_detrend and LRM
using Base.Threads     # Required for @threads in the sliding window filters
using ProgressMeter    # Required for @showprogress in the long convolution loops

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

function calculate_d8_flow(dem::Matrix{Float64}; cell_size=1.0)
    println("\n=========================================")
    println("   Hydrological Modeling: D8 Routing")
    println("=========================================")
    
    cols, rows = size(dem)
    
    # ESRI Standard D8 Directional Codes
    # 32  64  128
    # 16   X   1
    #  8   4   2
    flow_dir = fill(0, cols, rows)
    flow_acc = fill(1.0, cols, rows) # Every pixel starts with 1 unit of water
    
    # Mapping directions to matrix offsets (dc, dr)
    # Note: row increases going down, so dr=1 is South
    directions = [
        (1, 0, 1),        # East
        (1, 1, 2),        # South-East
        (0, 1, 4),        # South
        (-1, 1, 8),       # South-West
        (-1, 0, 16),      # West
        (-1, -1, 32),     # North-West
        (0, -1, 64),      # North
        (1, -1, 128)      # North-East
    ]
    
    println("Calculating Flow Direction...")
    # List to store (elevation, col, row) so we can sort them later
    elevations = Tuple{Float64, Int, Int}[]
    
    for r in 2:(rows-1)
        for c in 2:(cols-1)
            z_center = dem[c, r]
            if isnan(z_center)
                continue
            end
            
            push!(elevations, (z_center, c, r))
            
            max_drop = 0.0
            best_dir = 0
            
            for (dc, dr, code) in directions
                z_target = dem[c + dc, r + dr]
                if isnan(z_target)
                    continue
                end
                
                drop = z_center - z_target
                if drop > 0
                    # Diagonal distance is scaled by sqrt(2)
                    dist = (dc != 0 && dr != 0) ? cell_size * 1.41421356 : cell_size
                    slope = drop / dist
                    
                    if slope > max_drop
                        max_drop = slope
                        best_dir = code
                    end
                end
            end
            
            flow_dir[c, r] = best_dir
        end
    end
    
    println("Calculating Flow Accumulation (Routing virtual water)...")
    # Sort from highest elevation to lowest
    sort!(elevations, by = x -> x[1], rev = true)
    
    # Fast lookup for routing water
    dir_to_offset = Dict(
        1 => (1, 0), 2 => (1, 1), 4 => (0, 1), 8 => (-1, 1),
        16 => (-1, 0), 32 => (-1, -1), 64 => (0, -1), 128 => (1, -1)
    )
    
    for (_, c, r) in elevations
        dir = flow_dir[c, r]
        if dir > 0 # If it flows somewhere
            dc, dr = dir_to_offset[dir]
            # Pour the current cell's accumulated water into the downstream cell
            flow_acc[c + dc, r + dr] += flow_acc[c, r]
        end
    end
    
    println("Hydrological routing complete. Max accumulated flow: $(maximum(flow_acc)) pixels.")
    return flow_dir, flow_acc
end

"""
    calculate_dinfinity_flow(dem::Matrix{Float64}; cell_size=1.0)

Implements the Tarboton (1997) D-Infinity flow direction and accumulation algorithm.
Returns the continuous angle matrix (radians) and the accumulated flow matrix.
"""
function calculate_dinfinity_flow(dem::Matrix{Float64}; cell_size=1.0)
    println("\n=========================================")
    println("   Hydrology: D-Infinity (D∞) Routing")
    println("=========================================")
    
    cols, rows = size(dem)
    flow_angle = fill(NaN, cols, rows)
    flow_acc = fill(1.0, cols, rows) # Virtual raindrops
    
    # 8 Triangular facets (e1, e2) mapping to standard grid offsets
    # e1 is the direct neighbor, e2 is the diagonal neighbor
    facets = [
        ((1, 0),  (1, 1),   0.0),          # East to South-East
        ((0, 1),  (1, 1),   pi/2),         # South to South-East
        ((0, 1),  (-1, 1),  pi/2),         # South to South-West
        ((-1, 0), (-1, 1),  pi),           # West to South-West
        ((-1, 0), (-1, -1), pi),           # West to North-West
        ((0, -1), (-1, -1), 3*pi/2),       # North to North-West
        ((0, -1), (1, -1),  3*pi/2),       # North to North-East
        ((1, 0),  (1, -1),  0.0)           # East to North-East
    ]
    
    d1 = cell_size
    d2 = cell_size * sqrt(2.0) # Diagonal distance
    
    println("Calculating continuous D-Infinity slope angles...")
    elevations = Tuple{Float64, Int, Int}[]
    
    for r in 2:(rows-1)
        for c in 2:(cols-1)
            z0 = dem[c, r]
            if isnan(z0); continue; end
            
            push!(elevations, (z0, c, r))
            
            max_slope = 0.0
            best_angle = NaN
            
            # Evaluate all 8 facets
            for (i, ((dc1, dr1), (dc2, dr2), ac)) in enumerate(facets)
                z1 = dem[c+dc1, r+dr1]
                z2 = dem[c+dc2, r+dr2]
                
                if isnan(z1) || isnan(z2); continue; end
                
                s1 = (z0 - z1) / d1
                s2 = (z1 - z2) / d1
                
                # Math from Tarboton 1997
                theta = atan(s2 / s1)
                
                slope = 0.0
                angle = 0.0
                
                if s1 > 0 && s2 > 0 && theta > 0 && theta < pi/4
                    slope = sqrt(s1^2 + s2^2)
                    angle = ac + (i % 2 == 1 ? theta : pi/4 - theta)
                elseif s1 > 0 && (s2 <= 0 || theta <= 0)
                    slope = s1
                    angle = ac + (i % 2 == 1 ? 0.0 : pi/4)
                elseif s1 <= 0 && s2 > 0 && theta >= pi/4
                    slope = (z0 - z2) / d2
                    angle = ac + (i % 2 == 1 ? pi/4 : 0.0)
                end
                
                if slope > max_slope
                    max_slope = slope
                    best_angle = angle
                end
            end
            
            if max_slope > 0
                flow_angle[c, r] = best_angle
            end
        end
    end
    
    println("Proportioning flow accumulation (D∞ routing)...")
    # Sort from highest to lowest elevation
    sort!(elevations, by = x -> x[1], rev = true)
    
    for (_, c, r) in elevations
        angle = flow_angle[c, r]
        if isnan(angle); continue; end
        
        # Determine which grid cell quadrant the angle points towards
        # and proportion the water between the two nearest neighbors
        # (Simplified D-Infinity proportioning logic for orthogonal grid)
        
        # Calculate precise vector
        dx = cos(angle)
        dy = sin(angle)
        
        # Identify exact neighboring pixels
        nx1 = c + sign(dx)
        ny1 = r
        nx2 = c
        ny2 = r + sign(dy)
        
        # Proportional weights based on the angle
        w1 = abs(cos(angle))
        w2 = abs(sin(angle))
        
        # Pass the accumulated water downward
        if w1 > 0 && !isnan(dem[Int(nx1), Int(ny1)])
            flow_acc[Int(nx1), Int(ny1)] += flow_acc[c, r] * w1
        end
        
        if w2 > 0 && !isnan(dem[Int(nx2), Int(ny2)])
            flow_acc[Int(nx2), Int(ny2)] += flow_acc[c, r] * w2
        end
    end
    
    println("D∞ routing complete. Max flow: $(round(maximum(filter(!isnan, flow_acc)), digits=2)).")
    return flow_angle, flow_acc
end

"""
    fill_depressions(dem::Matrix{Float64}; epsilon=1e-5)

Implements the Planchon & Darboux (2001) algorithm to remove artificial pits from a DEM,
ensuring continuous hydrological flow. Epsilon creates a micro-gradient across flat areas.
"""
function fill_depressions(dem::Matrix{Float64}; epsilon=1e-5)
    println("\n=========================================")
    println("   Hydrology: Depression Filling (Sink Fill)")
    println("=========================================")
    
    cols, rows = size(dem)
    W = fill(Inf, cols, rows) # The water surface
    
    # 1. Initialize boundaries (water flows out of the map edges freely)
    for r in 1:rows
        W[1, r] = dem[1, r]
        W[cols, r] = dem[cols, r]
    end
    for c in 1:cols
        W[c, 1] = dem[c, 1]
        W[c, rows] = dem[c, rows]
    end
    
    # Preserve NaNs
    for r in 1:rows, c in 1:cols
        if isnan(dem[c, r])
            W[c, r] = NaN
        end
    end
    
    println("Flooding terrain and draining outward...")
    changed = true
    iterations = 0
    
    # 2. Iteratively drain the water surface
    while changed && iterations < 1000
        changed = false
        iterations += 1
        
        # Forward pass (Top-Left to Bottom-Right)
        for r in 2:(rows-1)
            for c in 2:(cols-1)
                if isnan(W[c, r]); continue; end
                
                min_neighbor_w = W[c, r]
                for dr in -1:1, dc in -1:1
                    if dr == 0 && dc == 0; continue; end
                    n_w = W[c+dc, r+dr]
                    if !isnan(n_w) && n_w < min_neighbor_w
                        min_neighbor_w = n_w
                    end
                end
                
                # The water level drops to the lowest neighbor's level (plus a tiny micro-gradient), 
                # but cannot drop below the physical dirt (the DEM).
                new_w = max(dem[c, r], min_neighbor_w + epsilon)
                if new_w < W[c, r]
                    W[c, r] = new_w
                    changed = true
                end
            end
        end
        
        # Backward pass (Bottom-Right to Top-Left) to ensure fast convergence
        for r in (rows-1):-1:2
            for c in (cols-1):-1:2
                if isnan(W[c, r]); continue; end
                
                min_neighbor_w = W[c, r]
                for dr in -1:1, dc in -1:1
                    if dr == 0 && dc == 0; continue; end
                    n_w = W[c+dc, r+dr]
                    if !isnan(n_w) && n_w < min_neighbor_w
                        min_neighbor_w = n_w
                    end
                end
                
                new_w = max(dem[c, r], min_neighbor_w + epsilon)
                if new_w < W[c, r]
                    W[c, r] = new_w
                    changed = true
                end
            end
        end
    end
    
    println("Depression filling converged after $iterations passes.")
    return W
end

"""
    calculate_slrm(dem::Matrix{Float64}; smoothing_radius=5, cell_size=1.0)

Computes the Slope Local Relief Model (SLRM).
Highlights anthropogenic cuts and terraces on steep mountainsides by isolating micro-slope variations.
"""
function calculate_slrm(dem::Matrix{Float64}; smoothing_radius=5, cell_size=1.0)
    println("\n=========================================")
    println("   Archaeology: Slope Local Relief Model")
    println("=========================================")
    
    cols, rows = size(dem)
    slope_map = fill(NaN, cols, rows)
    slrm = fill(NaN, cols, rows)
    
    p1 = Progress(rows - 2, dt=0.2, desc="Calculating Base Slope... ", color=:yellow)
    
    # 1. Calculate true slope (in degrees for human readability)
    Threads.@threads for r in 2:(rows - 1)
        for c in 2:(cols - 1)
            if isnan(dem[c, r]) || isnan(dem[c-1, r]) || isnan(dem[c+1, r]) ||
               isnan(dem[c, r-1]) || isnan(dem[c, r+1])
                continue
            end
            
            dz_dx = (dem[c+1, r] - dem[c-1, r]) / (2.0 * cell_size)
            dz_dy = (dem[c, r-1] - dem[c, r+1]) / (2.0 * cell_size)
            
            slope_map[c, r] = atand(sqrt(dz_dx^2 + dz_dy^2))
        end
        next!(p1)
    end
    
    p2 = Progress(rows, dt=0.2, desc="Extracting Micro-Slope... ", color=:magenta)
    
    # 2. Apply high-pass filter to the slope
    Threads.@threads for r in 1:rows
        for c in 1:cols
            if isnan(slope_map[c, r])
                continue
            end
            
            c_start = max(1, c - smoothing_radius)
            c_end   = min(cols, c + smoothing_radius)
            r_start = max(1, r - smoothing_radius)
            r_end   = min(rows, r + smoothing_radius)
            
            sum_s = 0.0
            count = 0
            
            for wr in r_start:r_end
                for wc in c_start:c_end
                    val = slope_map[wc, wr]
                    if !isnan(val)
                        sum_s += val
                        count += 1
                    end
                end
            end
            
            if count > 0
                macro_slope = sum_s / count
                slrm[c, r] = slope_map[c, r] - macro_slope
            end
        end
        next!(p2)
    end
    
    println("\nSLRM computation complete.")
    return slrm
end

"""
    calculate_msrm(dem::Matrix{Float64}; radii=[3, 10, 25])

Computes a Multi-Scale Relief Model (MSRM) by finding the maximum absolute magnitude 
across multiple LRM scales, preserving both fine walls and massive earthworks.
"""
function calculate_msrm(dem::Matrix{Float64}; radii=[3, 10, 25])
    println("\n=========================================")
    println("   Archaeology: Multi-Scale Relief Model")
    println("=========================================")
    
    cols, rows = size(dem)
    msrm = fill(0.0, cols, rows)
    valid_mask = falses(cols, rows)
    
    # Generate and composite the scales
    for (i, radius) in enumerate(radii)
        println("\n--- Processing Scale $i/$(length(radii)) (Radius: $radius) ---")
        
        # We can reuse our highly optimized LRM function
        current_lrm = calculate_lrm(dem; smoothing_radius=radius)
        
        # Merge using Maximum Absolute Deviation
        Threads.@threads for r in 1:rows
            for c in 1:cols
                val = current_lrm[c, r]
                if !isnan(val)
                    valid_mask[c, r] = true
                    # Keep whichever value deviates furthest from 0 (flat ground)
                    if abs(val) > abs(msrm[c, r])
                        msrm[c, r] = val
                    end
                end
            end
        end
    end
    
    # Restore NaNs to the empty areas
    Threads.@threads for r in 1:rows
        for c in 1:cols
            if !valid_mask[c, r]
                msrm[c, r] = NaN
            end
        end
    end
    
    println("\nMSRM synthesis complete across $(length(radii)) topological scales.")
    return msrm
end

"""
    calculate_tpi(dem::Matrix{Float64}; radius_pixels::Int=10)

Calculates the Topographic Position Index (TPI). 
Positive values indicate ridges/hills; negative values indicate valleys/ditches; 
values near zero indicate flat ground or constant slopes.
"""
function calculate_tpi(dem::Matrix{Float64}; radius_pixels::Int=10)
    println("Calculating Topographic Position Index (TPI, Radius=$radius_pixels)...")
    cols, rows = size(dem)
    tpi = fill(NaN, cols, rows)
    
    @showprogress for r in 1:rows
        for c in 1:cols
            z_0 = dem[c, r]
            if isnan(z_0)
                continue
            end
            
            min_c = max(1, c - radius_pixels)
            max_c = min(cols, c + radius_pixels)
            min_r = max(1, r - radius_pixels)
            max_r = min(rows, r + radius_pixels)
            
            window = dem[min_c:max_c, min_r:max_r]
            valid_pixels = filter(!isnan, window)
            
            if !isempty(valid_pixels)
                mean_z = sum(valid_pixels) / length(valid_pixels)
                tpi[c, r] = z_0 - mean_z
            end
        end
    end
    return tpi
end

"""
    calculate_local_dominance(dem::Matrix{Float64}, cell_size::Float64; search_radius::Float64=15.0)

Isolates true peaks by calculating the maximum vertical angle to any surrounding terrain.
Highly effective at separating burial mounds from natural terraced hillsides.
"""
function calculate_local_dominance(dem::Matrix{Float64}, cell_size::Float64; search_radius::Float64=15.0)
    println("Computing Local Dominance (Radius=$(search_radius)m)...")
    cols, rows = size(dem)
    dominance = fill(NaN, cols, rows)
    
    radius_pixels = ceil(Int, search_radius / cell_size)
    
    @showprogress for r in 1:rows
        for c in 1:cols
            z_0 = dem[c, r]
            if isnan(z_0)
                continue
            end
            
            max_elevation_angle = -Inf
            
            min_c = max(1, c - radius_pixels)
            max_c = min(cols, c + radius_pixels)
            min_r = max(1, r - radius_pixels)
            max_r = min(rows, r + radius_pixels)
            
            for nr in min_r:max_r
                for nc in min_c:max_c
                    if nc == c && nr == r
                        continue
                    end
                    
                    z_n = dem[nc, nr]
                    if isnan(z_n)
                        continue
                    end
                    
                    # Physical horizontal distance
                    dist = sqrt(((nc - c) * cell_size)^2 + ((nr - r) * cell_size)^2)
                    if dist <= search_radius
                        # Calculate the angle to the neighbor
                        angle = atan((z_n - z_0) / dist)
                        if angle > max_elevation_angle
                            max_elevation_angle = angle
                        end
                    end
                end
            end
            
            if max_elevation_angle != -Inf
                # Lower max surrounding angle = higher spatial dominance
                dominance[c, r] = -max_elevation_angle 
            end
        end
    end
    
    # Normalize for easier visual mapping (0.0 to 1.0)
    d_min = minimum(filter(!isnan, dominance))
    d_max = maximum(filter(!isnan, dominance))
    
    if d_max > d_min
        for i in eachindex(dominance)
            if !isnan(dominance[i])
                dominance[i] = (dominance[i] - d_min) / (d_max - d_min)
            end
        end
    end
    
    return dominance
end

# =====================================================================
# Frequency Domain Analysis (FFT)
# =====================================================================

"""
    highpass_filter_fft(dem::Matrix{Float64}; cutoff::Float64=15.0)

Transforms the DEM into the frequency domain using a 2D Fast Fourier Transform. 
Applies a high-pass filter to remove massive natural hills (low frequencies) 
and leaves only sharp, repeating geometric structures (plow marks, ridges).
"""
function highpass_filter_fft(dem::Matrix{Float64}; cutoff::Float64=15.0)
    println("Running 2D Fast Fourier Transform (High-Pass)...")
    cols, rows = size(dem)
    
    # FFT mathematics completely crash if they encounter NaNs. 
    # We must temporarily fill holes with the global mean elevation.
    valid_pixels = filter(!isnan, dem)
    mean_z = isempty(valid_pixels) ? 0.0 : mean(valid_pixels)
    
    clean_dem = copy(dem)
    replace!(clean_dem, NaN => mean_z)
    
    # 1. Transform to Frequency Domain
    freq_domain = fft(clean_dem)
    
    # 2. Shift the zero-frequency (the massive natural hills) to the geometric center
    freq_shifted = fftshift(freq_domain)
    
    center_c = div(cols, 2)
    center_r = div(rows, 2)
    
    # 3. Apply the High-Pass Mask (Delete the center)
    for r in 1:rows
        for c in 1:cols
            dist = sqrt((c - center_c)^2 + (r - center_r)^2)
            if dist <= cutoff
                freq_shifted[c, r] = 0.0 + 0.0im # Wipe out low frequencies
            end
        end
    end
    
    # 4. Inverse Shift and Inverse FFT back to Spatial Domain
    freq_ishifted = ifftshift(freq_shifted)
    filtered_dem_complex = ifft(freq_ishifted)
    
    # 5. Extract the Real numbers and re-apply original NaNs
    output_dem = real.(filtered_dem_complex)
    
    for i in eachindex(dem)
        if isnan(dem[i])
            output_dem[i] = NaN
        end
    end
    
    return output_dem
end

"""
    poisson_hole_fill(dem::Matrix{Float64}; max_iters::Int=1000, tolerance::Float64=1e-4)

Solves the Poisson/Laplace equation to mathematically reconstruct missing data (NaNs) 
in the DEM by simulating an elastic membrane stretching over the voids.
"""
function poisson_hole_fill(dem::Matrix{Float64}; max_iters::Int=1000, tolerance::Float64=1e-4)
    println("Solving Poisson Equation for Surface Reconstruction...")
    cols, rows = size(dem)
    output = copy(dem)
    
    # Identify which pixels are holes that need to be solved
    mask = isnan.(dem)
    
    # Pre-fill holes with the global mean to give the solver a stable starting guess
    valid_pixels = filter(!isnan, dem)
    mean_z = isempty(valid_pixels) ? 0.0 : mean(valid_pixels)
    output[mask] .= mean_z
    
    # Gauss-Seidel iterative solver
    @showprogress for iter in 1:max_iters
        max_diff = 0.0
        
        for r in 2:(rows-1)
            for c in 2:(cols-1)
                if mask[c, r]
                    old_val = output[c, r]
                    
                    # Compute the Laplacian neighborhood average
                    # Del^2 Z = 0
                    new_val = (output[c-1, r] + output[c+1, r] + output[c, r-1] + output[c, r+1]) / 4.0
                    
                    output[c, r] = new_val
                    
                    diff = abs(new_val - old_val)
                    if diff > max_diff
                        max_diff = diff
                    end
                end
            end
        end
        
        # Early stopping if the elastic membrane has settled
        if max_diff < tolerance
            println("Poisson solver converged after $iter iterations.")
            break
        end
    end
    
    return output
end

"""
    invert_canopy_lai(xs::Vector{Float64}, ys::Vector{Float64}, classes::Vector{Int}, grid_size::Float64; k::Float64=0.5)

Inverts the Beer-Lambert law to map the Leaf Area Index (LAI) of the forest canopy.
Takes raw point cloud coordinates and ASPRS classifications (2 = Ground).
"""
function invert_canopy_lai(xs::Vector{Float64}, ys::Vector{Float64}, classes::Vector{Int}, grid_size::Float64; k::Float64=0.5)
    println("Inverting Beer-Lambert Law for Canopy Density (LAI)...")
    
    min_x, max_x = extrema(xs)
    min_y, max_y = extrema(ys)
    
    cols = ceil(Int, (max_x - min_x) / grid_size)
    rows = ceil(Int, (max_y - min_y) / grid_size)
    
    total_counts = zeros(Int, cols, rows)
    ground_counts = zeros(Int, cols, rows)
    
    # 1. Grid the points and tally penetration
    @inbounds for i in 1:length(xs)
        c = ceil(Int, (xs[i] - min_x) / grid_size)
        r = ceil(Int, (ys[i] - min_y) / grid_size)
        
        # Safety bounds
        c = clamp(c, 1, cols)
        r = clamp(r, 1, rows)
        
        total_counts[c, r] += 1
        
        # ASPRS Class 2 is Bare Earth Ground
        if classes[i] == 2
            ground_counts[c, r] += 1
        end
    end
    
    # 2. Invert for LAI
    lai_map = fill(NaN, cols, rows)
    
    for r in 1:rows
        for c in 1:cols
            p_total = total_counts[c, r]
            p_ground = ground_counts[c, r]
            
            if p_total > 0
                # Prevent math domain errors if no points hit the ground or all hit the ground
                ratio = p_ground / p_total
                ratio = clamp(ratio, 0.001, 0.999) 
                
                # LAI = (-1 / k) * ln(P_ground / P_total)
                lai_map[c, r] = (-1.0 / k) * log(ratio)
            end
        end
    end
    
    return lai_map
end

# =====================================================================
# Topographic Detrending (Local Relief Model)
# =====================================================================

"""
    macro_gradient_detrend(dem::Matrix{Float64}; sigma::Float64=10.0, truncate::Float64=3.0)

Removes macro-topography (large mountains/hills) to isolate micro-topography (terraces/walls).
Uses a highly optimized separable 1D Gaussian convolution to create a trend surface, 
which is then subtracted from the original DEM.

- `sigma`: The spread of the Gaussian blur. Larger values preserve larger terrain features.
- `truncate`: How many standard deviations out to calculate before cutting off the kernel.
"""
function macro_gradient_detrend(dem::Matrix{Float64}; sigma::Float64=10.0, truncate::Float64=3.0)
    println("Calculating Macro-Gradient Trend Surface (Separable Gaussian)...")
    cols, rows = size(dem)
    
    # 1. Build the 1D Gaussian Kernel
    radius = ceil(Int, truncate * sigma)
    kernel_1d = zeros(Float64, 2 * radius + 1)
    
    kernel_sum = 0.0
    for i in -radius:radius
        val = exp(-(i^2) / (2.0 * sigma^2))
        kernel_1d[i + radius + 1] = val
        kernel_sum += val
    end
    kernel_1d ./= kernel_sum # Normalize so we don't alter the global elevation
    
    # Pre-allocate matrices for the separable passes
    temp_dem = copy(dem)
    macro_surface = copy(dem)
    detrended = fill(NaN, cols, rows)
    
    # 2. Horizontal Pass (X-axis)
    p1 = Progress(rows, dt=0.2, desc="Horizontal Blur Pass... ", color=:cyan)
    Threads.@threads for r in 1:rows
        for c in 1:cols
            if isnan(dem[c, r])
                continue
            end
            
            sum_z = 0.0
            sum_weight = 0.0
            
            for i in -radius:radius
                nc = c + i
                if 1 <= nc <= cols
                    z_val = dem[nc, r]
                    if !isnan(z_val)
                        weight = kernel_1d[i + radius + 1]
                        sum_z += z_val * weight
                        sum_weight += weight
                    end
                end
            end
            
            if sum_weight > 0
                temp_dem[c, r] = sum_z / sum_weight
            end
        end
        next!(p1)
    end
    
    # 3. Vertical Pass (Y-axis)
    p2 = Progress(cols, dt=0.2, desc="Vertical Blur Pass... ", color=:blue)
    Threads.@threads for c in 1:cols
        for r in 1:rows
            if isnan(temp_dem[c, r])
                continue
            end
            
            sum_z = 0.0
            sum_weight = 0.0
            
            for j in -radius:radius
                nr = r + j
                if 1 <= nr <= rows
                    z_val = temp_dem[c, nr]
                    if !isnan(z_val)
                        weight = kernel_1d[j + radius + 1]
                        sum_z += z_val * weight
                        sum_weight += weight
                    end
                end
            end
            
            if sum_weight > 0
                macro_surface[c, r] = sum_z / sum_weight
            end
        end
        next!(p2)
    end
    
    # 4. Detrending (The Subtraction)
    println("Subtracting trend surface to isolate micro-topography...")
    for r in 1:rows
        for c in 1:cols
            if !isnan(dem[c, r]) && !isnan(macro_surface[c, r])
                # By subtracting the smooth mountain, the slope becomes a flat 0.0 plane
                # Terraces will pop out as positive/negative deviations from 0.0
                detrended[c, r] = dem[c, r] - macro_surface[c, r]
            end
        end
    end
    
    return detrended
end

end