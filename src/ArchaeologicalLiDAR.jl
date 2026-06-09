module ArchaeologicalLiDAR

# Import external dependencies that will be used across submodules
using PointClouds
using Reexport
using ProgressMeter

# Include our internal submodules
include("Filtering.jl")
include("TerrainModels.jl")
include("Evaluation.jl")
include("Archaeology.jl")
include("Geometry.jl")
include("Visualization.jl")

@reexport using .Filtering
@reexport using .Evaluation
@reexport using .Archaeology
@reexport using .TerrainModels
@reexport using .Geometry
@reexport using .Visualization

# Export the submodules so users can access them directly
# e.g., using ArchaeologicalLiDAR; ArchaeologicalLiDAR.Filtering.run_csf()
# export Filtering, TerrainModels, Evaluation, Archaeology

end # module
