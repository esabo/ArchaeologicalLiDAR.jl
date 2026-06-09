module Filtering

using PointClouds
using GeoInterface
using Extents
using NearestNeighbors
using Statistics
using DelaunayTriangulation
using LinearAlgebra

export progressive_morphological_filter, cloth_simulation_filter, hierarchical_cloth_simulation_filter,
    statistical_outlier_removal, progressive_tin_densification, hybrid_csf_tin_filter,
    height_outlier_removal, return_based_filter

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

# --- Pure Math Morphology (No Black-Box Packages) ---
function local_minimum(mat::Matrix{Float64}, radius::Int)
    x_max, y_max = size(mat)
    out = copy(mat)
    for y in 1:y_max
        for x in 1:x_max
            # Safe bounding boxes implicitly handle map edges
            x_start = max(1, x - radius)
            x_end = min(x_max, x + radius)
            y_start = max(1, y - radius)
            y_end = min(y_max, y + radius)
            
            m = mat[x, y]
            for wy in y_start:y_end
                for wx in x_start:x_end
                    if mat[wx, wy] < m
                        m = mat[wx, wy]
                    end
                end
            end
            out[x, y] = m
        end
    end
    return out
end

function local_maximum(mat::Matrix{Float64}, radius::Int)
    x_max, y_max = size(mat)
    out = copy(mat)
    for y in 1:y_max
        for x in 1:x_max
            x_start = max(1, x - radius)
            x_end = min(x_max, x + radius)
            y_start = max(1, y - radius)
            y_end = min(y_max, y + radius)
            
            m = mat[x, y]
            for wy in y_start:y_end
                for wx in x_start:x_end
                    if mat[wx, wy] > m
                        m = mat[wx, wy]
                    end
                end
            end
            out[x, y] = m
        end
    end
    return out
end

# --- Interpolation Utility ---
function fill_missing_raster!(matrix)
    x_max, y_max = size(matrix)
    out = copy(matrix)
    missing_count = sum(ismissing, out)
    max_iter = 200 
    iter = 0
    
    while missing_count > 0 && iter < max_iter
        temp = copy(out)
        for y in 1:y_max
            for x in 1:x_max
                if ismissing(out[x, y])
                    neighbors = Float64[]
                    x > 1 && !ismissing(out[x-1, y]) && push!(neighbors, out[x-1, y])
                    x < x_max && !ismissing(out[x+1, y]) && push!(neighbors, out[x+1, y])
                    y > 1 && !ismissing(out[x, y-1]) && push!(neighbors, out[x, y-1])
                    y < y_max && !ismissing(out[x, y+1]) && push!(neighbors, out[x, y+1])
                    
                    if !isempty(neighbors)
                        temp[x, y] = sum(neighbors) / length(neighbors)
                    end
                end
            end
        end
        out = temp
        missing_count = sum(ismissing, out)
        iter += 1
    end
    
    if missing_count > 0
        global_min = minimum(skipmissing(out))
        replace!(out, missing => global_min)
    end
    
    return Array{Float64}(out)
end
# -----------------------------

function progressive_morphological_filter(cloud::PointCloud; 
                                          cell_size=1.0, 
                                          max_window_radius=30, 
                                          slope=0.15, 
                                          initial_distance=0.5, 
                                          max_terrain_slope=20.0, 
                                          elevation_threshold=1.5) 
    
    println("Manually rasterizing initial minimum surface...")
    xmin, xmax = minimum(cloud.x), maximum(cloud.x)
    ymin, ymax = minimum(cloud.y), maximum(cloud.y)
    
    cols = floor(Int, (xmax - xmin) / cell_size) + 1
    rows = floor(Int, (ymax - ymin) / cell_size) + 1
    
    min_surface = Matrix{Union{Missing, Float64}}(missing, cols, rows)
    
    # 1. Exact manual point mapping
    for i in 1:length(cloud)
        c = floor(Int, (cloud.x[i] - xmin) / cell_size) + 1
        r = floor(Int, (cloud.y[i] - ymin) / cell_size) + 1
        
        c = clamp(c, 1, cols)
        r = clamp(r, 1, rows)
        
        if ismissing(min_surface[c, r]) || cloud.z[i] < min_surface[c, r]
            min_surface[c, r] = cloud.z[i]
        end
    end
    
    current_surface = fill_missing_raster!(min_surface)

    println("Applying morphological opening iterations...")
    max_allowed_radius = (minimum(size(current_surface)) - 1) ÷ 2
    actual_max_radius = min(max_window_radius, max_allowed_radius)
    
    k_sizes = Int[]
    k = 1
    while k <= actual_max_radius
        push!(k_sizes, k)
        k *= 2
    end
    if k_sizes[end] < actual_max_radius
        push!(k_sizes, actual_max_radius)
    end
    
    for (idx, k) in enumerate(k_sizes)
        prev_k = idx == 1 ? 0 : k_sizes[idx-1]
        window_size_meters = (2 * k + 1) * cell_size
        prev_window_meters = (2 * prev_k + 1) * cell_size
        
        dh = slope * (window_size_meters - prev_window_meters) + initial_distance
        dh = min(dh, max_terrain_slope) 
        
        # Pure Julia Morphology
        eroded = local_minimum(current_surface, k)
        opened_surface = local_maximum(eroded, k)
        
        for i in eachindex(current_surface)
            if current_surface[i] - opened_surface[i] > dh
                current_surface[i] = opened_surface[i]
            end
        end
    end
    
    println("Mapping ground mask back to point cloud...")
    n_points = length(cloud)
    is_ground = falses(n_points)
    
    # 2. Identical mapping lookup
    for i in 1:n_points
        x = cloud.x[i]
        y = cloud.y[i]
        z = cloud.z[i]
        
        c = floor(Int, (x - xmin) / cell_size) + 1
        r = floor(Int, (y - ymin) / cell_size) + 1
        
        c = clamp(c, 1, cols)
        r = clamp(r, 1, rows)
        
        raster_z = current_surface[c, r]
        
        if z <= raster_z + elevation_threshold
            is_ground[i] = true
        end
    end
    
    return is_ground
end

function cloth_simulation_filter(cloud::PointCloud; 
                                 resolution=1.5, 
                                 max_iterations=500, # Increased cap to handle huge mountains
                                 rigidity=1,
                                 distance_threshold=0.5,
                                 stop_threshold=0.05) # NEW: Stop if cloth moves less than 5cm
    
    println("Inverting point cloud and building collision grid...")
    xmin, xmax = minimum(cloud.x), maximum(cloud.x)
    ymin, ymax = minimum(cloud.y), maximum(cloud.y)
    
    cols = floor(Int, (xmax - xmin) / resolution) + 1
    rows = floor(Int, (ymax - ymin) / resolution) + 1
    
    inverted_surface = Matrix{Float64}(undef, cols, rows)
    fill!(inverted_surface, -Inf)
    
    n_points = length(cloud)
    for i in 1:n_points
        c = floor(Int, (cloud.x[i] - xmin) / resolution) + 1
        r = floor(Int, (cloud.y[i] - ymin) / resolution) + 1
        c = clamp(c, 1, cols)
        r = clamp(r, 1, rows)
        
        inv_z = -cloud.z[i]
        if inv_z > inverted_surface[c, r]
            inverted_surface[c, r] = inv_z
        end
    end
    
    global_min_inv_z = maximum(cloud.z) * -1.0 
    for i in eachindex(inverted_surface)
        if inverted_surface[i] == -Inf
            inverted_surface[i] = global_min_inv_z
        end
    end
    
    println("Simulating cloth physics...")
    global_max_inv_z = minimum(cloud.z) * -1.0
    cloth = fill(global_max_inv_z + 1.0, cols, rows)
    gravity = 0.5
    
    for iter in 1:max_iterations
        # Save a snapshot of the cloth before gravity and tension
        old_cloth = copy(cloth)
        
        for i in eachindex(cloth)
            cloth[i] -= gravity
        end
        
        for i in eachindex(cloth)
            if cloth[i] < inverted_surface[i]
                cloth[i] = inverted_surface[i]
            end
        end
        
        for r_iter in 1:rigidity
            temp_cloth = copy(cloth)
            for y in 1:rows
                for x in 1:cols
                    neighbors = 0.0
                    count = 0
                    if x > 1; neighbors += cloth[x-1, y]; count += 1; end
                    if x < cols; neighbors += cloth[x+1, y]; count += 1; end
                    if y > 1; neighbors += cloth[x, y-1]; count += 1; end
                    if y < rows; neighbors += cloth[x, y+1]; count += 1; end
                    
                    if count > 0
                        avg = neighbors / count
                        new_z = (cloth[x, y] + avg) / 2.0
                        temp_cloth[x, y] = max(new_z, inverted_surface[x, y])
                    end
                end
            end
            cloth = temp_cloth
        end
        
        # FIX: Check if the cloth has settled
        max_movement = maximum(abs.(old_cloth .- cloth))
        if max_movement < stop_threshold
            println("Cloth settled dynamically after $iter iterations.")
            break
        end
        
        if iter == max_iterations
            println("Warning: Cloth hit max iterations ($max_iterations) before settling.")
        end
    end
    
    println("Extracting ground points based on cloth proximity...")
    is_ground = falses(n_points)
    
    for i in 1:n_points
        c = floor(Int, (cloud.x[i] - xmin) / resolution) + 1
        r = floor(Int, (cloud.y[i] - ymin) / resolution) + 1
        c = clamp(c, 1, cols)
        r = clamp(r, 1, rows)
        
        inv_z = -cloud.z[i]
        
        if (cloth[c, r] - inv_z) <= distance_threshold
            is_ground[i] = true
        end
    end
    
    println("CSF Complete: Found $(sum(is_ground)) ground points.")
    return is_ground
end

function hierarchical_cloth_simulation_filter(cloud::PointCloud; 
                                              coarse_res=3.0, coarse_rig=4, coarse_dist=2.0,
                                              fine_res=1.0, fine_rig=2, fine_dist=0.5,
                                              max_iterations=500)
    
    println("\n=== Phase 1: Coarse Multi-Scale Pass ===")
    # Run the bulldozer pass to knock out large buildings
    coarse_mask = cloth_simulation_filter(cloud; 
        resolution=coarse_res, 
        max_iterations=max_iterations, 
        rigidity=coarse_rig, 
        distance_threshold=coarse_dist
    )
    
    # Identify which points survived
    candidate_indices = findall(coarse_mask)
    n_candidates = length(candidate_indices)
    println("Coarse pass retained $n_candidates / $(length(cloud)) points as ground candidates.")
    
    # Create a temporary sub-cloud of just the candidates
    fine_cloud = PointCloud((
        x = cloud.x[candidate_indices],
        y = cloud.y[candidate_indices],
        z = cloud.z[candidate_indices]
    ))
    
    println("\n=== Phase 2: Fine Multi-Scale Pass ===")
    # Run the detail pass on the remaining terrain
    fine_mask = cloth_simulation_filter(fine_cloud; 
        resolution=fine_res, 
        max_iterations=max_iterations, 
        rigidity=fine_rig, 
        distance_threshold=fine_dist
    )
    
    # Map the final surviving points back to their original index in the master cloud
    final_is_ground = falses(length(cloud))
    for (i, original_idx) in enumerate(candidate_indices)
        if fine_mask[i]
            final_is_ground[original_idx] = true
        end
    end
    
    println("\nHierarchical CSF Complete: Found $(sum(final_is_ground)) final ground points.")
    return final_is_ground
end

function statistical_outlier_removal(cloud::PointCloud, current_ground_mask::BitVector; 
                                     k=10, multiplier=1.0)
    
    println("\n=== Phase 3: Statistical Outlier Removal (SOR) ===")
    
    # Extract only the points that our previous filter thinks are "ground"
    ground_idx = findall(current_ground_mask)
    if isempty(ground_idx)
        return current_ground_mask
    end
    
    # Format for KDTree: a 3xN matrix of Float64
    ground_pts = hcat(cloud.x[ground_idx], cloud.y[ground_idx], cloud.z[ground_idx])'
    
    println("Building K-D Tree for $(length(ground_idx)) points...")
    tree = KDTree(ground_pts)
    
    # Find k nearest neighbors (k+1 because the point finds itself at distance 0)
    println("Calculating local neighborhood distances...")
    idxs, dists = knn(tree, ground_pts, k + 1, true)
    
    # Calculate the mean distance to neighbors for each point (ignoring the 0 distance to itself)
    mean_dists = [mean(d[2:end]) for d in dists]
    
    # Calculate global statistics
    global_mean = mean(mean_dists)
    global_std = std(mean_dists)
    
    # Define the mathematical threshold for an outlier
    threshold = global_mean + (multiplier * global_std)
    
    # Filter the points
    new_mask = copy(current_ground_mask)
    outlier_count = 0
    
    for (i, master_idx) in enumerate(ground_idx)
        if mean_dists[i] > threshold
            new_mask[master_idx] = false # mathematically delete the outlier
            outlier_count += 1
        end
    end
    
    println("SOR Complete: Deleted $outlier_count floating outliers.")
    return new_mask
end

function progressive_tin_densification(cloud::PointCloud; 
                                       grid_size=15.0, 
                                       max_distance=1.0, 
                                       max_angle_deg=15.0, 
                                       max_iterations=5)
    
    println("\n=== Phase 1: Finding TIN Seed Points ===")
    n_points = length(cloud)
    is_ground = falses(n_points)
    
    xmin, xmax = minimum(cloud.x), maximum(cloud.x)
    ymin, ymax = minimum(cloud.y), maximum(cloud.y)
    
    cols = floor(Int, (xmax - xmin) / grid_size) + 1
    rows = floor(Int, (ymax - ymin) / grid_size) + 1
    
    # Grid to store the index of the lowest point in each cell
    min_z_indices = fill(0, cols, rows)
    min_zs = fill(Inf, cols, rows)
    
    for i in 1:n_points
        c = floor(Int, (cloud.x[i] - xmin) / grid_size) + 1
        r = floor(Int, (cloud.y[i] - ymin) / grid_size) + 1
        
        if cloud.z[i] < min_zs[c, r]
            min_zs[c, r] = cloud.z[i]
            min_z_indices[c, r] = i
        end
    end
    
    # Mark seeds as initial ground truth
    seed_count = 0
    for idx in min_z_indices
        if idx > 0
            is_ground[idx] = true
            seed_count += 1
        end
    end
    println("Initialized base terrain with $seed_count seed points.")
    
    # Pre-calculate max angle threshold in radians
    max_angle_rad = deg2rad(max_angle_deg)
    
    println("\n=== Phase 2: Iterative Densification ===")
    for iter in 1:max_iterations
        ground_idx = findall(is_ground)
        unclassified_idx = findall(.!is_ground)
        
        # Build 2D Delaunay Triangulation of current ground points
        pts = zeros(2, length(ground_idx))
        pts[1, :] .= cloud.x[ground_idx]
        pts[2, :] .= cloud.y[ground_idx]
        
        tri = triangulate(pts)
        
        points_added = 0
        
        # Check every unclassified point against the TIN
        for u_idx in unclassified_idx
            px, py, pz = cloud.x[u_idx], cloud.y[u_idx], cloud.z[u_idx]
            
            # Locate which triangle the 2D point falls inside
            triangle = find_triangle(tri, (px, py))
            
            # Ensure it's a valid interior triangle
            if DelaunayTriangulation.is_ghost_triangle(triangle)
                continue
            end
            
            i, j, k = triangle[1], triangle[2], triangle[3]
            
            # Map back to original point cloud indices
            idx1, idx2, idx3 = ground_idx[i], ground_idx[j], ground_idx[k]
            
            # Extract 3D vertices
            V1 = [cloud.x[idx1], cloud.y[idx1], cloud.z[idx1]]
            V2 = [cloud.x[idx2], cloud.y[idx2], cloud.z[idx2]]
            V3 = [cloud.x[idx3], cloud.y[idx3], cloud.z[idx3]]
            P  = [px, py, pz]
            
            # Calculate distance from point to the 3D plane of the triangle
            # Normal vector of the plane: cross product of two edges
            normal = cross(V2 - V1, V3 - V1)
            norm_length = norm(normal)
            if norm_length == 0
                continue # Degenerate triangle
            end
            normal ./= norm_length
            
            # Orthogonal distance
            distance = abs(dot(normal, P - V1))
            
            if distance > max_distance
                continue
            end
            
            # Calculate angles between point and vertices to prevent jumping up walls
            angle1 = abs(atan(pz - V1[3], norm(P[1:2] - V1[1:2])))
            angle2 = abs(atan(pz - V2[3], norm(P[1:2] - V2[1:2])))
            angle3 = abs(atan(pz - V3[3], norm(P[1:2] - V3[1:2])))
            
            max_angle = max(angle1, angle2, angle3)
            
            if max_angle <= max_angle_rad
                is_ground[u_idx] = true
                points_added += 1
            end
        end
        
        println("Iteration $iter: Added $points_added new points to the mesh.")
        if points_added == 0
            println("Mesh stabilized. Breaking early.")
            break
        end
    end
    
    println("\nPTD Complete: Found $(sum(is_ground)) ground points.")
    return is_ground
end

function hybrid_csf_tin_filter(cloud::PointCloud; 
                               c_res=2.0, c_rig=4, c_dist=2.0,
                               f_res=1.0, f_rig=2, f_dist=0.5,
                               tin_max_dist=1.5, tin_max_angle_deg=35.0, tin_max_iters=15,
                               sor_k=10, sor_mult=2.5) # Relaxed SOR to not delete cliffs
    
    println("\n=============================================")
    println("      ULTIMATE HYBRID FILTER PIPELINE")
    println("=============================================")
    
    # --- PHASE 1: H-CSF (The Shield) ---
    println("\n[1/3] Running Hierarchical CSF for Smart Seeds...")
    # We swallow the print statements from the inner function to keep the console clean
    is_ground = redirect_stdout(devnull) do
        hierarchical_cloth_simulation_filter(cloud; 
            coarse_res=c_res, coarse_rig=c_rig, coarse_dist=c_dist,
            fine_res=f_res, fine_rig=f_rig, fine_dist=f_dist
        )
    end
    println("H-CSF extracted $(sum(is_ground)) highly accurate seed points.")
    
    # --- PHASE 2: TIN Densification (The Scalpel) ---
    println("\n[2/3] Running PTD Triangulation to climb steep walls...")
    max_angle_rad = deg2rad(tin_max_angle_deg)
    
    for iter in 1:tin_max_iters
        ground_idx = findall(is_ground)
        unclassified_idx = findall(.!is_ground)
        
        pts = zeros(2, length(ground_idx))
        pts[1, :] .= cloud.x[ground_idx]
        pts[2, :] .= cloud.y[ground_idx]
        
        tri = triangulate(pts)
        points_added = 0
        
        for u_idx in unclassified_idx
            px, py, pz = cloud.x[u_idx], cloud.y[u_idx], cloud.z[u_idx]
            triangle = find_triangle(tri, (px, py))
            
            if DelaunayTriangulation.is_ghost_triangle(triangle)
                continue
            end
            
            i, j, k = triangle[1], triangle[2], triangle[3]
            idx1, idx2, idx3 = ground_idx[i], ground_idx[j], ground_idx[k]
            
            V1 = [cloud.x[idx1], cloud.y[idx1], cloud.z[idx1]]
            V2 = [cloud.x[idx2], cloud.y[idx2], cloud.z[idx2]]
            V3 = [cloud.x[idx3], cloud.y[idx3], cloud.z[idx3]]
            P  = [px, py, pz]
            
            normal = cross(V2 - V1, V3 - V1)
            norm_length = norm(normal)
            if norm_length == 0; continue; end
            normal ./= norm_length
            
            distance = abs(dot(normal, P - V1))
            if distance > tin_max_dist; continue; end
            
            angle1 = abs(atan(pz - V1[3], norm(P[1:2] - V1[1:2])))
            angle2 = abs(atan(pz - V2[3], norm(P[1:2] - V2[1:2])))
            angle3 = abs(atan(pz - V3[3], norm(P[1:2] - V3[1:2])))
            
            if max(angle1, angle2, angle3) <= max_angle_rad
                is_ground[u_idx] = true
                points_added += 1
            end
        end
        
        println("  -> TIN Iteration $iter: Added $points_added points")
        if points_added == 0 break end
    end
    
    # --- PHASE 3: Statistical Outlier Removal (The Broom) ---
    println("\n[3/3] Running Statistical Outlier Removal...")
    # Again, swallow the inner prints
    final_ground = redirect_stdout(devnull) do
        statistical_outlier_removal(cloud, is_ground; k=sor_k, multiplier=sor_mult)
    end
    
    deleted = sum(is_ground) - sum(final_ground)
    println("SOR deleted $deleted floating anomalies.")
    println("\nHybrid Pipeline Complete! Final ground points: $(sum(final_ground))")
    
    return final_ground
end

function height_outlier_removal(cloud::PointCloud, current_mask::BitVector; 
                                min_z::Float64=-500.0, max_z::Float64=8850.0) # Defaults: Dead Sea to Mt. Everest
    
    println("\n=== Filtering: Height-Based Outlier Removal ===")
    
    new_mask = copy(current_mask)
    outlier_count = 0
    
    for i in 1:length(cloud)
        # Only check points that haven't already been filtered out
        if new_mask[i]
            z = cloud.z[i]
            if z < min_z || z > max_z
                new_mask[i] = false
                outlier_count += 1
            end
        end
    end
    
    println("Height Filter Complete: Removed $outlier_count points outside Z bounds [$min_z, $max_z].")
    return new_mask
end


function return_based_filter(cloud::PointCloud, current_mask::BitVector; keep=:last)
    println("\n=== Filtering: Return-Based Filter ($keep returns) ===")
    
    # Ensure the cloud actually contains waveform return metadata
    if !hasproperty(cloud, :return_number) || !hasproperty(cloud, :number_of_returns)
        println("Warning: PointCloud is missing return metadata. Skipping return filter.")
        return current_mask
    end
    
    new_mask = copy(current_mask)
    filtered_count = 0
    
    for i in 1:length(cloud)
        if new_mask[i]
            ret_num = cloud.return_number[i]
            num_rets = cloud.number_of_returns[i]
            
            keep_point = false
            
            if keep == :last
                # The pulse hit the dirt (or a very thick branch) and stopped
                keep_point = (ret_num == num_rets)
            elseif keep == :first
                # The pulse hit the top of the canopy
                keep_point = (ret_num == 1)
            elseif keep == :single
                # The pulse hit solid ground with no canopy interference
                keep_point = (num_rets == 1)
            else
                throw(ArgumentError("Invalid keep parameter. Use :first, :last, or :single."))
            end
            
            if !keep_point
                new_mask[i] = false
                filtered_count += 1
            end
        end
    end
    
    println("Return Filter Complete: Removed $filtered_count points.")
    return new_mask
end

end # module Filtering