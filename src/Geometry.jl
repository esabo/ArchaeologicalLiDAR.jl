module Geometry

using ..PointClouds # Pull in your main point cloud data structure
using NearestNeighbors
using LinearAlgebra
using Base.Threads
using ProgressMeter
using Random # Add this near your other 'using' statements

export estimate_normals_pca, ransac_plane_fit, extract_iss_keypoints, compute_fpfh,
    ransac_sphere_fit, ransac_cylinder_fit

"""
    estimate_normals_pca(cloud; k_neighbors=15)

Calculates the 3D surface normal and curvature for every point in the cloud.
"""
function estimate_normals_pca(cloud; k_neighbors::Int=15)
    println("\n=========================================")
    println("   Geometry: PCA Normal & Curvature Estimation")
    println("=========================================")
    
    n_points = length(cloud.x)
    
    # Pre-allocate output arrays
    # Normals is a 3xN matrix (dx, dy, dz for every point)
    normals = zeros(Float64, 3, n_points)
    curvatures = zeros(Float64, n_points)
    
    println("Building KD-Tree for spatial queries...")
    pts = hcat(cloud.x, cloud.y, cloud.z)'
    tree = KDTree(pts)
    
    p = Progress(n_points, dt=0.2, desc="Computing 3D Normals... ", color=:blue)
    
    Threads.@threads for i in 1:n_points
        # 1. Neighborhood Query
        query_pt = [cloud.x[i], cloud.y[i], cloud.z[i]]
        idxs, _ = knn(tree, query_pt, k_neighbors, true)
        
        # 2. Calculate the Centroid
        cx, cy, cz = 0.0, 0.0, 0.0
        for idx in idxs
            cx += cloud.x[idx]
            cy += cloud.y[idx]
            cz += cloud.z[idx]
        end
        cx /= k_neighbors
        cy /= k_neighbors
        cz /= k_neighbors
        
        # 3. Build the 3x3 Covariance Matrix manually for speed (avoids allocations)
        cov = zeros(3, 3)
        for idx in idxs
            dx = cloud.x[idx] - cx
            dy = cloud.y[idx] - cy
            dz = cloud.z[idx] - cz
            
            cov[1,1] += dx*dx; cov[1,2] += dx*dy; cov[1,3] += dx*dz
            cov[2,1] += dy*dx; cov[2,2] += dy*dy; cov[2,3] += dy*dz
            cov[3,1] += dz*dx; cov[3,2] += dz*dy; cov[3,3] += dz*dz
        end
        cov ./= k_neighbors
        
        # 4. Eigen Decomposition
        # Using Symmetric() tells Julia to use a faster, highly-optimized LAPACK routine
        F = eigen(Symmetric(cov))
        
        # Julia's eigen() sorts eigenvalues in ascending order.
        # F.values[1] is the smallest eigenvalue.
        # F.vectors[:, 1] is the corresponding eigenvector (the normal).
        normals[:, i] .= F.vectors[:, 1]
        
        # 5. Estimate Surface Curvature
        sum_eig = F.values[1] + F.values[2] + F.values[3]
        if sum_eig > 1e-8
            curvatures[i] = F.values[1] / sum_eig
        end
        
        # 6. Normal Orientation Check
        # Normals are ambiguous (they can point up or down). 
        # For terrain/aerial LiDAR, we force all normals to face generally "up" (+Z).
        if normals[3, i] < 0
            normals[:, i] .*= -1.0
        end
        
        next!(p)
    end
    
    println("PCA Geometry computation complete.")
    return normals, curvatures
end

"""
    ransac_plane_fit(cloud::PointCloud; max_iterations=1000, distance_threshold=0.1)

Iteratively finds the dominant mathematical plane in a 3D point cloud.
Returns the plane parameters (A, B, C, D) and a BitVector mask of the inlier points.
"""
function ransac_plane_fit(cloud::PointCloud; max_iterations=1000, distance_threshold=0.1)
    println("\n=========================================")
    println("   Geometry: RANSAC Plane Detection")
    println("=========================================")
    
    n_points = length(cloud.x)
    if n_points < 3
        throw(ArgumentError("Point cloud must have at least 3 points to fit a plane."))
    end
    
    best_inliers = falses(n_points)
    best_inlier_count = 0
    best_plane = (0.0, 0.0, 0.0, 0.0) # A, B, C, D
    
    p = Progress(max_iterations, dt=0.2, desc="RANSAC Iterations... ", color=:yellow)
    
    for iter in 1:max_iterations
        # 1. Randomly select 3 points to form a triangle
        idx1 = rand(1:n_points)
        idx2 = rand(1:n_points)
        idx3 = rand(1:n_points)
        
        # Ensure they are distinct points
        if idx1 == idx2 || idx2 == idx3 || idx1 == idx3
            continue
        end
        
        x1, y1, z1 = cloud.x[idx1], cloud.y[idx1], cloud.z[idx1]
        x2, y2, z2 = cloud.x[idx2], cloud.y[idx2], cloud.z[idx2]
        x3, y3, z3 = cloud.x[idx3], cloud.y[idx3], cloud.z[idx3]
        
        # 2. Formulate the plane equation
        # Calculate two vectors laying on the plane
        v1x, v1y, v1z = x2 - x1, y2 - y1, z2 - z1
        v2x, v2y, v2z = x3 - x1, y3 - y1, z3 - z1
        
        # The cross product yields the normal vector (A, B, C)
        A = v1y * v2z - v1z * v2y
        B = v1z * v2x - v1x * v2z
        C = v1x * v2y - v1y * v2x
        
        # Normalize the normal vector
        norm_len = sqrt(A^2 + B^2 + C^2)
        if norm_len < 1e-6
            continue # The 3 points are in a straight line; they don't form a plane
        end
        
        A /= norm_len
        B /= norm_len
        C /= norm_len
        
        # Calculate the scalar offset D
        D = -(A * x1 + B * y1 + C * z1)
        
        # 3. Verify: Evaluate the model against all other points
        current_inliers = falses(n_points)
        current_count = 0
        
        for i in 1:n_points
            # Distance from a 3D point to a plane is |Ax + By + Cz + D| 
            # (Because we already normalized A, B, C, the denominator is 1)
            dist = abs(A * cloud.x[i] + B * cloud.y[i] + C * cloud.z[i] + D)
            
            if dist <= distance_threshold
                current_inliers[i] = true
                current_count += 1
            end
        end
        
        # 4. Save the model if it is the best one we've seen so far
        if current_count > best_inlier_count
            best_inlier_count = current_count
            best_inliers = current_inliers
            best_plane = (A, B, C, D)
        end
        
        next!(p)
    end
    
    println("RANSAC complete. Dominant plane found with $(best_inlier_count) inliers.")
    return best_plane, best_inliers
end

"""
    extract_iss_keypoints(cloud; search_radius=0.5, gamma_21=0.975, gamma_32=0.975)

Extracts Intrinsic Shape Signature (ISS) keypoints from the point cloud.
Returns a BitVector mask where `true` indicates a stable keypoint.
"""
function extract_iss_keypoints(cloud::PointCloud; search_radius=0.5, gamma_21=0.975, gamma_32=0.975)
    println("\n=========================================")
    println("   Geometry: ISS Keypoint Extraction")
    println("=========================================")
    
    n_points = length(cloud.x)
    keypoints = falses(n_points)
    lambda_3_array = fill(-1.0, n_points)
    
    println("Building KD-Tree for spherical queries...")
    pts = hcat(cloud.x, cloud.y, cloud.z)'
    tree = KDTree(pts)
    
    p = Progress(n_points, dt=0.2, desc="Evaluating ISS Geometries... ", color=:green)
    
    # Pass 1: Compute eigenvalues and filter by ISS shape thresholds
    Threads.@threads for i in 1:n_points
        query_pt = [cloud.x[i], cloud.y[i], cloud.z[i]]
        idxs = inrange(tree, query_pt, search_radius)
        
        # We need enough neighbors to form a reliable 3D shape (min 5)
        if length(idxs) < 5
            next!(p)
            continue
        end
        
        # Calculate Centroid
        cx, cy, cz = 0.0, 0.0, 0.0
        for idx in idxs
            cx += cloud.x[idx]; cy += cloud.y[idx]; cz += cloud.z[idx]
        end
        k_count = length(idxs)
        cx /= k_count; cy /= k_count; cz /= k_count
        
        # Calculate Scatter Matrix (Distance-weighted Covariance)
        cov = zeros(3, 3)
        weight_sum = 0.0
        
        for idx in idxs
            dx = cloud.x[idx] - cx
            dy = cloud.y[idx] - cy
            dz = cloud.z[idx] - cz
            
            # Inverse distance weighting (add small epsilon to avoid div-by-zero)
            dist = sqrt(dx^2 + dy^2 + dz^2) + 1e-6 
            w = 1.0 / dist
            weight_sum += w
            
            cov[1,1] += w*dx*dx; cov[1,2] += w*dx*dy; cov[1,3] += w*dx*dz
            cov[2,1] += w*dy*dx; cov[2,2] += w*dy*dy; cov[2,3] += w*dy*dz
            cov[3,1] += w*dz*dx; cov[3,2] += w*dz*dy; cov[3,3] += w*dz*dz
        end
        cov ./= weight_sum
        
        # Eigen Decomposition (Symmetric for speed)
        F = eigen(Symmetric(cov))
        
        # Julia sorts ascending: L1 (smallest), L2 (mid), L3 (largest)
        # Standard math literature sorts descending. Let's map them:
        L3 = F.values[1] # Smallest
        L2 = F.values[2] # Mid
        L1 = F.values[3] # Largest
        
        if L1 > 1e-8
            # The ISS Rule: Ensure the eigenvalues drop significantly, meaning 
            # it is a distinct 3D corner, not a 1D line or 2D plane.
            if (L2 / L1) < gamma_21 && (L3 / L2) < gamma_32
                lambda_3_array[i] = L3
            end
        end
        next!(p)
    end
    
    # Pass 2: Non-Maximum Suppression (NMS)
    println("\nApplying Non-Maximum Suppression...")
    Threads.@threads for i in 1:n_points
        if lambda_3_array[i] > 0.0
            query_pt = [cloud.x[i], cloud.y[i], cloud.z[i]]
            idxs = inrange(tree, query_pt, search_radius)
            
            is_max = true
            for idx in idxs
                if i != idx && lambda_3_array[idx] > lambda_3_array[i]
                    is_max = false
                    break
                end
            end
            
            if is_max
                keypoints[i] = true
            end
        end
    end
    
    println("ISS Extraction Complete. Found $(sum(keypoints)) highly stable anchor points.")
    return keypoints
end

"""
    compute_fpfh(cloud, normals, keypoint_mask; search_radius=1.0, bins=11)

Calculates the 33-dimensional Fast Point Feature Histogram for every detected keypoint.
Returns a matrix of size (33, N_keypoints).
"""
function compute_fpfh(cloud::PointCloud, normals::Matrix{Float64}, keypoint_mask::BitVector; search_radius=1.0, bins=11)
    println("\n=========================================")
    println("   Geometry: FPFH Descriptor Calculation")
    println("=========================================")
    
    n_points = length(cloud.x)
    key_idxs = findall(keypoint_mask)
    n_keys = length(key_idxs)
    
    if n_keys == 0
        throw(ArgumentError("No keypoints provided. Run ISS extraction first."))
    end
    
    # Output is 3 histograms (alpha, phi, theta) concatenated
    fpfh_features = zeros(Float64, bins * 3, n_keys)
    
    pts = hcat(cloud.x, cloud.y, cloud.z)'
    tree = KDTree(pts)
    
    # Inline function to compute Darboux frame angular features between two points
    function compute_spfh_angles(p1, n1, p2, n2)
        dp = p2 - p1
        dist = norm(dp)
        if dist < 1e-6
            return 0.0, 0.0, 0.0, false
        end
        dp ./= dist
        
        # Darboux coordinate frame
        v = cross(dp, n1)
        w = cross(n1, v)
        
        alpha = dot(v, n2)
        phi = dot(n1, dp)
        theta = atan(dot(w, n2), dot(n1, n2))
        
        return alpha, phi, theta, true
    end
    
    # Binning utility
    function get_bin(val, min_val, max_val, num_bins)
        norm_val = (val - min_val) / (max_val - min_val)
        bin = floor(Int, norm_val * num_bins) + 1
        return clamp(bin, 1, num_bins)
    end
    
    p = Progress(n_keys, dt=0.2, desc="Extracting FPFH Signatures... ", color=:magenta)
    
    Threads.@threads for k in 1:n_keys
        idx_p = key_idxs[k]
        p_p = [cloud.x[idx_p], cloud.y[idx_p], cloud.z[idx_p]]
        n_p = normals[:, idx_p]
        
        neighbors = inrange(tree, p_p, search_radius)
        if length(neighbors) < 3
            next!(p)
            continue
        end
        
        # Accumulate the FPFH histogram
        weight_sum = 0.0
        
        for idx_q in neighbors
            if idx_p == idx_q; continue; end
            
            p_q = [cloud.x[idx_q], cloud.y[idx_q], cloud.z[idx_q]]
            n_q = normals[:, idx_q]
            
            alpha, phi, theta, valid = compute_spfh_angles(p_p, n_p, p_q, n_q)
            
            if valid
                # Physical distance weight for FPFH
                dist = norm(p_p - p_q)
                w = 1.0 / dist
                weight_sum += w
                
                # Standard Darboux boundaries:
                # Alpha: [-1.0, 1.0], Phi: [-1.0, 1.0], Theta: [-pi, pi]
                b_alpha = get_bin(alpha, -1.0, 1.0, bins)
                b_phi   = get_bin(phi, -1.0, 1.0, bins)
                b_theta = get_bin(theta, -pi, pi, bins)
                
                fpfh_features[b_alpha, k] += w
                fpfh_features[bins + b_phi, k] += w
                fpfh_features[2*bins + b_theta, k] += w
            end
        end
        
        # Normalize the histogram so it sums to 1.0 (makes it scale-invariant)
        if weight_sum > 0
            fpfh_features[:, k] ./= (weight_sum * 3.0) 
        end
        
        next!(p)
    end
    
    println("FPFH Signatures computed for $(n_keys) anchor points.")
    return fpfh_features
end

"""
    ransac_sphere_fit(cloud::PointCloud; max_iterations=1000, distance_threshold=0.1)

Iteratively finds the dominant mathematical sphere in a 3D point cloud.
Returns the sphere parameters (cx, cy, cz, radius) and a BitVector mask of the inlier points.
"""
function ransac_sphere_fit(cloud::PointCloud; max_iterations=1000, distance_threshold=0.1)
    println("\n=========================================")
    println("   Geometry: RANSAC Sphere Detection")
    println("=========================================")
    
    n_points = length(cloud.x)
    if n_points < 4
        throw(ArgumentError("Point cloud must have at least 4 points to fit a sphere."))
    end
    
    best_inliers = falses(n_points)
    best_inlier_count = 0
    best_sphere = (0.0, 0.0, 0.0, 0.0) # cx, cy, cz, r
    
    p = Progress(max_iterations, dt=0.2, desc="RANSAC Sphere Iterations... ", color=:yellow)
    
    for iter in 1:max_iterations
        # 1. Randomly select 4 points
        idx = rand(1:n_points, 4)
        if length(unique(idx)) < 4
            continue # Ensure 4 distinct points
        end
        
        x = [cloud.x[i] for i in idx]
        y = [cloud.y[i] for i in idx]
        z = [cloud.z[i] for i in idx]
        
        # 2. Set up the linear system Ax = b
        A = zeros(4, 4)
        b = zeros(4)
        for i in 1:4
            A[i, 1] = 2.0 * x[i]
            A[i, 2] = 2.0 * y[i]
            A[i, 3] = 2.0 * z[i]
            A[i, 4] = -1.0
            b[i] = x[i]^2 + y[i]^2 + z[i]^2
        end
        
        # Protect against singular/collinear matrices (points in a straight line/flat plane)
        if abs(det(A)) < 1e-6
            continue
        end
        
        # Solve for [cx, cy, cz, D]
        sol = A \ b
        cx, cy, cz = sol[1], sol[2], sol[3]
        D = sol[4]
        
        # Calculate radius
        r_squared = cx^2 + cy^2 + cz^2 - D
        if r_squared < 0
            continue # Mathematically impossible sphere
        end
        r = sqrt(r_squared)
        
        # 3. Verify: Evaluate the model against all other points
        current_inliers = falses(n_points)
        current_count = 0
        
        for i in 1:n_points
            dist_to_center = sqrt((cloud.x[i] - cx)^2 + (cloud.y[i] - cy)^2 + (cloud.z[i] - cz)^2)
            # A point is an inlier if its distance to the center is roughly equal to the radius
            if abs(dist_to_center - r) <= distance_threshold
                current_inliers[i] = true
                current_count += 1
            end
        end
        
        # 4. Save the best model
        if current_count > best_inlier_count
            best_inlier_count = current_count
            best_inliers = current_inliers
            best_sphere = (cx, cy, cz, r)
        end
        
        next!(p)
    end
    
    println("Sphere RANSAC complete. Dominant sphere found with $(best_inlier_count) inliers.")
    return best_sphere, best_inliers
end

"""
    ransac_cylinder_fit(cloud::PointCloud, normals::Matrix{Float64}; max_iterations=1000, distance_threshold=0.1)

Iteratively finds the dominant cylinder in a 3D point cloud using points and their PCA normals.
"""
function ransac_cylinder_fit(cloud::PointCloud, normals::Matrix{Float64}; max_iterations=1000, distance_threshold=0.1)
    println("\n=========================================")
    println("   Geometry: RANSAC Cylinder Detection")
    println("=========================================")
    
    n_points = length(cloud.x)
    best_inliers = falses(n_points)
    best_inlier_count = 0
    best_cylinder = (zeros(3), zeros(3), 0.0) # point_on_axis, axis_direction, radius
    
    p = Progress(max_iterations, dt=0.2, desc="RANSAC Cylinder Iterations... ", color=:yellow)
    
    for iter in 1:max_iterations
        # 1. Randomly select 2 distinct points
        idx1, idx2 = rand(1:n_points, 2)
        if idx1 == idx2; continue; end
        
        p1 = [cloud.x[idx1], cloud.y[idx1], cloud.z[idx1]]
        p2 = [cloud.x[idx2], cloud.y[idx2], cloud.z[idx2]]
        n1 = normals[:, idx1]
        n2 = normals[:, idx2]
        
        # 2. Calculate cylinder axis (cross product of the two surface normals)
        axis_dir = cross(n1, n2)
        axis_len = norm(axis_dir)
        
        # If normals are perfectly parallel, they don't define a cylinder
        if axis_len < 1e-3
            continue
        end
        axis_dir ./= axis_len
        
        # 3. Calculate a point on the central axis and the radius
        # (Simplified projection method for RANSAC hypotheses)
        w = p1 - p2
        u_cross_v = cross(n1, n2)
        
        # Distance between the two normal-lines
        shortest_dist = abs(dot(w, u_cross_v)) / norm(u_cross_v)
        
        # Assume radius is roughly the distance from p1 to the calculated axis
        # (This is a heuristic approximation to generate the hypothesis quickly)
        radius = norm(cross(p1 - p2, axis_dir)) / 2.0 
        axis_pt = p1 - (n1 .* radius)
        
        # 4. Verify against all points
        current_inliers = falses(n_points)
        current_count = 0
        
        for i in 1:n_points
            pt = [cloud.x[i], cloud.y[i], cloud.z[i]]
            # Distance from point to the 3D axis line
            dist_to_axis = norm(cross(pt - axis_pt, axis_dir))
            
            # It's an inlier if the distance to the axis equals the radius
            if abs(dist_to_axis - radius) <= distance_threshold
                # Additionally check if the point's normal aligns with the expected cylinder normal
                expected_normal = (pt - axis_pt) - dot(pt - axis_pt, axis_dir) * axis_dir
                expected_normal ./= norm(expected_normal)
                
                if abs(dot(normals[:, i], expected_normal)) > 0.8 # Normal must be within ~36 degrees
                    current_inliers[i] = true
                    current_count += 1
                end
            end
        end
        
        if current_count > best_inlier_count
            best_inlier_count = current_count
            best_inliers = current_inliers
            best_cylinder = (axis_pt, axis_dir, radius)
        end
        
        next!(p)
    end
    
    println("Cylinder RANSAC complete. Dominant cylinder found with $(best_inlier_count) inliers.")
    return best_cylinder, best_inliers
end

end # module Geometry
