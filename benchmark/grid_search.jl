using DelimitedFiles
using PointClouds
using ArchaeologicalLiDAR.Filtering
using ArchaeologicalLiDAR.Evaluation

function run_csf_grid_search()
    FILE_PATH = "data/samp11.txt"

    println("=========================================")
    println("   Automated Hyperparameter Grid Search")
    println("=========================================")

    println("Loading point cloud: $FILE_PATH")
    raw_data = readdlm(FILE_PATH)
    xs = Float64.(raw_data[:, 1])
    ys = Float64.(raw_data[:, 2])
    zs = Float64.(raw_data[:, 3])
    cloud = PointCloud((x=xs, y=ys, z=zs))
    
    # ISPRS Ground Truth Dictionary (0 = Bare Earth)
    true_ground = raw_data[:, 4] .== 0.0 

    # --- Define the Hyperparameter Space ---
    # We will test 3 x 4 x 3 = 36 total combinations
    resolutions = [1.0, 1.5, 2.0]
    rigidities = [1, 2, 3, 4]
    distance_thresholds = [0.5, 1.0, 1.5]

    best_error = Inf
    best_params = (;)
    best_metrics = (;)

    total_runs = length(resolutions) * length(rigidities) * length(distance_thresholds)
    current_run = 0

    println("Starting CSF Grid Search ($total_runs combinations)...\n")

    for res in resolutions
        for rig in rigidities
            for dist in distance_thresholds
                current_run += 1
                
                # Print a dynamic progress bar
                print("\rTesting [$current_run/$total_runs] -> res: $res | rig: $rig | dist: $dist       ")
                
                # Run the filter silently
                predicted = redirect_stdout(devnull) do
                    cloth_simulation_filter(cloud; 
                        resolution=res, 
                        max_iterations=500, 
                        rigidity=rig, 
                        distance_threshold=dist
                    )
                end
                
                # Evaluate
                metrics = calculate_metrics(predicted, true_ground)
                
                # Check if this is the new high score
                if metrics.TotalError < best_error
                    best_error = metrics.TotalError
                    best_params = (resolution=res, rigidity=rig, distance_threshold=dist)
                    best_metrics = metrics
                end
            end
        end
    end

    println("\n\n=========================================")
    println("         🏆 GRID SEARCH COMPLETE 🏆")
    println("=========================================")
    println("Optimal CSF Parameters Found:")
    println("Resolution:         ", best_params.resolution)
    println("Rigidity:           ", best_params.rigidity)
    println("Distance Threshold: ", best_params.distance_threshold)
    
    print_metrics(best_metrics)
end

run_csf_grid_search()

function run_hierarchical_grid_search()
    FILE_PATH = "data/samp11.txt"

    println("=========================================")
    println("   Hierarchical CSF Grid Search")
    println("=========================================")

    println("Loading point cloud: $FILE_PATH")
    raw_data = readdlm(FILE_PATH)
    xs = Float64.(raw_data[:, 1])
    ys = Float64.(raw_data[:, 2])
    zs = Float64.(raw_data[:, 3])
    cloud = PointCloud((x=xs, y=ys, z=zs))
    
    true_ground = raw_data[:, 4] .== 0.0 

    # --- Define the Constrained Hyperparameter Space ---
    # Coarse pass: large grids, stiff cloth, wide catch-zones
    c_res_opts  = [2.0, 3.0]
    c_rig_opts  = [3, 4]
    c_dist_opts = [1.0, 2.0]
    
    # Fine pass: small grids, flexible cloth, tight catch-zones
    f_res_opts  = [1.0, 1.5]
    f_rig_opts  = [1, 2]
    f_dist_opts = [0.5, 1.0]

    # Create all 64 possible combinations
    param_space = Iterators.product(c_res_opts, c_rig_opts, c_dist_opts, f_res_opts, f_rig_opts, f_dist_opts)
    total_runs = length(param_space)

    best_error = Inf
    best_params = (;)
    best_metrics = (;)

    println("Starting search across $total_runs combinations...\n")

    current_run = 0
    for (cr, cg, cd, fr, fg, fd) in param_space
        current_run += 1
        print("\rTesting [$current_run/$total_runs] -> Coarse($cr, $cg, $cd) | Fine($fr, $fg, $fd)       ")
        
        predicted = redirect_stdout(devnull) do
            hierarchical_cloth_simulation_filter(cloud; 
                coarse_res=cr, coarse_rig=cg, coarse_dist=cd,
                fine_res=fr, fine_rig=fg, fine_dist=fd,
                max_iterations=500
            )
        end
        
        metrics = calculate_metrics(predicted, true_ground)
        
        if metrics.TotalError < best_error
            best_error = metrics.TotalError
            best_params = (
                coarse_res=cr, coarse_rig=cg, coarse_dist=cd,
                fine_res=fr, fine_rig=fg, fine_dist=fd
            )
            best_metrics = metrics
        end
    end

    println("\n\n=========================================")
    println("         🏆 GRID SEARCH COMPLETE 🏆")
    println("=========================================")
    println("Optimal Hierarchical Parameters Found:")
    println("  Coarse Pass: Res=", best_params.coarse_res, " | Rig=", best_params.coarse_rig, " | Dist=", best_params.coarse_dist)
    println("  Fine Pass:   Res=", best_params.fine_res,   " | Rig=", best_params.fine_rig,   " | Dist=", best_params.fine_dist)
    
    print_metrics(best_metrics)
end

run_hierarchical_grid_search()