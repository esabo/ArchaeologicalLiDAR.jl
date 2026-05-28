using DelimitedFiles
using PointClouds
using ArchaeologicalLiDAR.Filtering
using ArchaeologicalLiDAR.Evaluation

# --- 1. Configuration ---
# Point this to one of the downloaded ISPRS reference files (e.g., samp11.txt, samp21.txt)
FILE_PATH = "data/samp11.txt" 
CELL_SIZE = 1.5

println("=========================================")
println("   ISPRS Legacy Text Benchmark Tool")
println("=========================================")

# --- 2. Custom ISPRS Text Ingestor ---
println("\nReading ISPRS Text File: $FILE_PATH")

# DelimitedFiles will automatically parse the space/tab-separated X Y Z Label format
raw_data = readdlm(FILE_PATH)

xs = Float64.(raw_data[:, 1])
ys = Float64.(raw_data[:, 2])
zs = Float64.(raw_data[:, 3])

# Create a clean PointCloud object manually
cloud = PointCloud((x=xs, y=ys, z=zs))
println("Loaded $(length(cloud)) points.")

# --- 3. Extract Human Ground Truth ---
println("Extracting human-labeled ground truth...")
# The ISPRS reference files use a binary flag in the 4th column.
# Note: Depending on the specific file version, 1 might mean ground and 0 object, 
# or vice versa. Usually, the smaller number of points are the objects.
# We will assume Flag == 0 is bare earth (modify if your specific download differs)
flags = raw_data[:, 4]
true_ground = flags .== 0.0 

println("Human Label: Found $(sum(true_ground)) true ground points.")

# --- 4. Run Our Algorithm ---
println("\nRunning Progressive Morphological Filter (PMF)...")

# ISPRS 'Samp11' is a mix of steep slopes and buildings. 
# We need a slightly higher max_distance to handle the slopes.
predicted_ground = progressive_morphological_filter(cloud; 
    cell_size=2.0, 
    max_window_radius=15, 
    slope=0.35,                # Realistic slope allowance
    initial_distance=0.5, 
    max_terrain_slope=25.0,    # Let the algorithm climb 25-meter hills without deleting them
    elevation_threshold=1.5    # Strict 1.5m tolerance for accepting ground points
)

# --- 5. Evaluate Performance ---
metrics = calculate_metrics(predicted_ground, true_ground)
print_metrics(metrics)

println("\nRunning Cloth Simulation Filter (CSF)...")
predicted_ground = cloth_simulation_filter(cloud; 
    resolution=1.5,       
    max_iterations=500,    # High cap, let the dynamic stopping do the work
    rigidity=4,            # 1 = Highly flexible to hug the steep slopes
    distance_threshold=1.0 # 1.0m catch zone
)
metrics = calculate_metrics(predicted_ground, true_ground)
print_metrics(metrics)

println("\nRunning Hierarchical Cloth Simulation Filter...")
predicted_ground = hierarchical_cloth_simulation_filter(cloud; 
    coarse_res=2.0, coarse_rig=4, coarse_dist=2.0,
    fine_res=1.0, fine_rig=2, fine_dist=0.5
)

# Pass the results into the SOR cleaner
# k=10 neighbors, multiplier=1.0 standard deviations (aggressive cleanup)
cleaned_ground = statistical_outlier_removal(cloud, predicted_ground; k=10, multiplier=1.0)

# Evaluate the final cleaned mask
metrics = calculate_metrics(cleaned_ground, true_ground)
print_metrics(metrics)

println("\nRunning Progressive TIN Densification (PTD)...")
predicted_ground = progressive_tin_densification(cloud; 
    grid_size=15.0,        
    max_distance=1.5,      # Increased from 1.0 to catch rougher terrain
    max_angle_deg=35.0,    # Increased from 15 to 35. Let it climb the hill!
    max_iterations=15      # Allow more growth cycles
)

metrics = calculate_metrics(predicted_ground, true_ground)
print_metrics(metrics)

# Progressive TIN Densification (PTD): 21.5% Error (Struggles with vertical retaining walls)
# Progressive Morphological Filter (PMF): 16.3% Error (Struggles with large roof sizes)
# Hierarchical Cloth Simulation (H-CSF): 13.8% Error

println("\nExecuting Hybrid Engine...")
predicted_ground = hybrid_csf_tin_filter(cloud; 
    # 1. H-CSF Optimal Parameters
    c_res=2.0, c_rig=4, c_dist=2.0,
    f_res=1.0, f_rig=2, f_dist=0.5,
    
    # 2. TIN Parameters (Let it climb!)
    tin_max_dist=1.5, 
    tin_max_angle_deg=35.0, 
    tin_max_iters=15,
    
    # 3. SOR Parameters (Relaxed)
    sor_k=10, 
    sor_mult=2.5
)

metrics = calculate_metrics(predicted_ground, true_ground)
print_metrics(metrics)
