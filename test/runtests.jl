using Test
using PointClouds
using PointCloudRasterizers
using GeoArrays
using ArchaeologicalLiDAR.Filtering
using ArchaeologicalLiDAR.TerrainModels
using ArchaeologicalLiDAR.Evaluation # Added the new module

# --- Mock Data Generation ---
function generate_synthetic_cloud()
    xs = Float64[]
    ys = Float64[]
    zs = Float64[]
    
    # 1. Generate flat ground (10x10 meter grid, z = 0) -> 121 points
    for x in 0.0:1.0:10.0
        for y in 0.0:1.0:10.0
            push!(xs, x)
            push!(ys, y)
            push!(zs, 0.0)
        end
    end
    
    # 2. Add some "trees" and "buildings" -> 3 points
    push!(xs, 5.0, 5.5, 8.0)
    push!(ys, 5.0, 5.5, 2.0)
    push!(zs, 15.0, 12.0, 20.0)
    
    table = (x=xs, y=ys, z=zs)
    return PointCloud(table)
end

# --- The Test Suite ---
@testset "ArchaeologicalLiDAR.jl Test Suite" begin

    @testset "Filtering Module - PMF" begin
        cloud = generate_synthetic_cloud()
        ground_mask = progressive_morphological_filter(cloud; cell_size=1.0)
        
        @test length(ground_mask) == length(cloud)
        @test sum(ground_mask) == 121
    end

    @testset "Evaluation Module - ISPRS Metrics" begin
        cloud = generate_synthetic_cloud()
        
        # We know exactly how we built the synthetic cloud:
        # The first 121 points are true ground, the last 3 are trees.
        true_ground = trues(length(cloud))
        true_ground[122:124] .= false 
        
        # Run our algorithm to get predictions
        predicted_ground = progressive_morphological_filter(cloud; cell_size=1.0)
        
        # Calculate performance
        metrics = calculate_metrics(predicted_ground, true_ground)
        print_metrics(metrics)
        
        # For a flat 10x10 grid, the PMF should have 0% error across the board.
        @test metrics.TypeI == 0.0
        @test metrics.TypeII == 0.0
        @test metrics.TotalError == 0.0
        @test metrics.F1 == 1.0
    end

    @testset "TerrainModels Module - DEM & DSM" begin
        cloud = generate_synthetic_cloud()
        ground_mask = progressive_morphological_filter(cloud; cell_size=1.0)
        dem = generate_dem(cloud, ground_mask; cell_size=1.0)
        dsm = generate_dsm(cloud; cell_size=1.0)
        
        @test dem isa GeoArrays.GeoArray
        @test dsm isa GeoArrays.GeoArray
        
        dem_max = maximum(skipmissing(dem.A))
        @test dem_max == 0.0
        
        dsm_max = maximum(skipmissing(dsm.A))
        @test dsm_max == 20.0
    end

end