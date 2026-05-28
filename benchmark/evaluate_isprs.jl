using PointClouds
using ArchaeologicalLiDAR.Filtering
using ArchaeologicalLiDAR.Evaluation

# --- 1. Configuration ---
# Point this to a downloaded ISPRS or standard classified .laz file
FILE_PATH = "../data/samp11.laz" 
CELL_SIZE = 1.0

println("=========================================")
println("   ISPRS LiDAR Filter Benchmark Tool")
println("=========================================")

# --- 2. Load Data ---
println("\nLoading Benchmark File: $FILE_PATH")
cloud = PointCloud(FILE_PATH)
println("Loaded $(length(cloud)) points.")

# --- 3. Extract Human Ground Truth ---
println("Extracting human-labeled ground truth...")
# Note: In PointClouds.jl, standard LAS attributes are usually loaded automatically.
# We check if 'classification' is available. If not, the file isn't a benchmark file.
if !haskey(cloud.attributes, :classification)
    error("This LiDAR file does not contain classification labels! Cannot run benchmark.")
end

# Class 2 is the ASPRS standard for Bare Earth / Ground
classifications = cloud.attributes[:classification]
true_ground = classifications .== 2
println("Human Label: Found $(sum(true_ground)) true ground points.")

# --- 4. Run Our Algorithm ---
println("\nRunning Progressive Morphological Filter (PMF)...")
# Note: You will tune these parameters per ISPRS sample type 
# (e.g., urban vs. forested requires different window sizes)
predicted_ground = progressive_morphological_filter(cloud; 
    cell_size=CELL_SIZE, 
    max_window_radius=20, 
    slope=0.15, 
    initial_distance=0.5, 
    max_distance=1.5
)

# --- 5. Evaluate Performance ---
metrics = calculate_metrics(predicted_ground, true_ground)
print_metrics(metrics)