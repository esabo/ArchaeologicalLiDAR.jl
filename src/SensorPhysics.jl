module SensorPhysics

export correct_bathymetric_refraction, radiometric_correction, deconvolve_terrain_wiener

using ProgressMeter
using FFTW
using Statistics

# =====================================================================
# Bathymetric LiDAR: Snell's Law Refraction Correction
# =====================================================================

"""
    correct_bathymetric_refraction(xs::Vector{Float64}, ys::Vector{Float64}, zs::Vector{Float64}, 
                                   sensor_pos::Tuple{Float64, Float64, Float64}, water_level::Float64;
                                   n_air::Float64=1.00029, n_water::Float64=1.333)

Corrects the optical distortion of underwater LiDAR points caused by the change in the 
speed of light and the physical bending of the laser beam at the air-water interface.

Returns three new vectors `(true_xs, true_ys, true_zs)` containing the corrected 3D point cloud.
"""
function correct_bathymetric_refraction(xs::Vector{Float64}, ys::Vector{Float64}, zs::Vector{Float64}, 
                                        sensor_pos::Tuple{Float64, Float64, Float64}, water_level::Float64;
                                        n_air::Float64=1.00029, n_water::Float64=1.333)
    
    println("Applying Vectorized Snell's Law for Bathymetric Correction...")
    num_points = length(xs)
    
    true_xs = copy(xs)
    true_ys = copy(ys)
    true_zs = copy(zs)
    
    # Pre-calculate the refractive ratio
    r = n_air / n_water
    r_sq = r^2
    
    # The water surface normal vector (pointing straight up)
    nx, ny, nz = 0.0, 0.0, 1.0
    
    sx, sy, sz = sensor_pos
    
    p = Progress(num_points, dt=0.2, desc="Correcting Photons... ", color=:blue)
    
    Threads.@threads for i in 1:num_points
        @inbounds px, py, pz = xs[i], ys[i], zs[i]
        
        # If the point is above water, it doesn't need correction
        if pz >= water_level
            continue
        end
        
        # 1. Define the naive incident vector (from Sensor to Raw Point)
        vx = px - sx
        vy = py - sy
        vz = pz - sz
        
        # 2. Find where the laser pierced the water surface
        # We find the scalar 't' where the Z coordinate equals the water_level
        t_surface = (water_level - sz) / vz
        
        hit_x = sx + t_surface * vx
        hit_y = sy + t_surface * vy
        hit_z = water_level
        
        # 3. Calculate the normalized incident vector (v_norm)
        inc_dist = sqrt((hit_x - sx)^2 + (hit_y - sy)^2 + (hit_z - sz)^2)
        v_norm_x = (hit_x - sx) / inc_dist
        v_norm_y = (hit_y - sy) / inc_dist
        v_norm_z = (hit_z - sz) / inc_dist
        
        # 4. Apply Vectorized Snell's Law to find the true refracted direction
        # c = -n • v
        c = -(nx * v_norm_x + ny * v_norm_y + nz * v_norm_z)
        
        # Refraction physics equation
        term2 = r * c - sqrt(1.0 - r_sq * (1.0 - c^2))
        
        u_x = r * v_norm_x + term2 * nx
        u_y = r * v_norm_y + term2 * ny
        u_z = r * v_norm_z + term2 * nz
        
        # 5. Fix the Velocity Error
        # The naive underwater distance was calculated using the speed of light in air.
        # We shrink it by dividing by the refractive index of water.
        naive_underwater_dist = sqrt((px - hit_x)^2 + (py - hit_y)^2 + (pz - hit_z)^2)
        true_underwater_dist = naive_underwater_dist / n_water
        
        # 6. Plot the true XYZ coordinate
        true_xs[i] = hit_x + (u_x * true_underwater_dist)
        true_ys[i] = hit_y + (u_y * true_underwater_dist)
        true_zs[i] = hit_z + (u_z * true_underwater_dist)
        
        next!(p)
    end
    
    return true_xs, true_ys, true_zs
end


# =====================================================================
# Inverse Problems: Radiometry
# =====================================================================

"""
    radiometric_correction(dem_z::Matrix{Float64}, dem_intensity::Matrix{Float64}, sensor_z::Float64; cell_size::Float64=1.0, calibration_c::Float64=1.0)

Inverts the LiDAR radar equation to strip away topographic shading and distance 
distortions, recovering the true material reflectance (albedo) of the surface.
"""
function radiometric_correction(dem_z::Matrix{Float64}, dem_intensity::Matrix{Float64}, sensor_z::Float64; cell_size::Float64=1.0, calibration_c::Float64=1.0)
    println("Running Radiometric Inversion...")
    cols, rows = size(dem_z)
    reflectance = fill(NaN, cols, rows)
    
    p = Progress(rows - 2, dt=0.2, desc="Inverting Radiometry... ", color=:yellow)
    
    Threads.@threads for r in 2:(rows-1)
        for c in 2:(cols-1)
            z0 = dem_z[c, r]
            i_obs = dem_intensity[c, r]
            
            if isnan(z0) || isnan(i_obs)
                continue
            end
            
            # 1. Calculate physical range (R) from sensor to ground pixel
            # Assuming the sensor was directly overhead for this calculation
            R = sensor_z - z0 
            
            # 2. Calculate the local slope (Angle of Incidence) using finite differences
            dz_dx = (dem_z[c+1, r] - dem_z[c-1, r]) / (2.0 * cell_size)
            dz_dy = (dem_z[c, r+1] - dem_z[c, r-1]) / (2.0 * cell_size)
            
            if isnan(dz_dx) || isnan(dz_dy)
                continue
            end
            
            # Slope angle alpha in radians
            slope_rad = atan(sqrt(dz_dx^2 + dz_dy^2))
            
            # 3. Inverse Radar Equation: rho = (I * R^2) / (C * cos(alpha))
            cos_alpha = cos(slope_rad)
            if cos_alpha > 0.01 # Prevent division by zero on sheer cliffs
                reflectance[c, r] = (i_obs * R^2) / (calibration_c * cos_alpha)
            end
        end
        next!(p)
    end
    
    return reflectance
end


# =====================================================================
# Inverse Problems: Terrain Deconvolution (Super-Resolution)
# =====================================================================

"""
    deconvolve_terrain_wiener(dem::Matrix{Float64}; psf_sigma::Float64=1.5, snr::Float64=10.0)

Applies a Wiener filter in the frequency domain to invert the Gaussian blur 
caused by the physical footprint of the airborne laser beam. 

- `psf_sigma`: The standard deviation of the laser's Gaussian footprint (in pixels).
- `snr`: The estimated Signal-to-Noise Ratio. Lower values suppress more noise but reduce sharpening.
"""
function deconvolve_terrain_wiener(dem::Matrix{Float64}; psf_sigma::Float64=1.5, snr::Float64=10.0)
    println("Running Wiener Deconvolution (Terrain Super-Resolution)...")
    cols, rows = size(dem)
    
    # 1. Handle NaNs safely
    valid_pixels = filter(!isnan, dem)
    mean_z = isempty(valid_pixels) ? 0.0 : mean(valid_pixels)
    
    clean_dem = copy(dem)
    replace!(clean_dem, NaN => mean_z)
    
    # 2. Construct the Point Spread Function (PSF)
    # The laser footprint is modeled as a 2D Gaussian
    psf = zeros(Float64, cols, rows)
    center_c = div(cols, 2) + 1
    center_r = div(rows, 2) + 1
    
    psf_sum = 0.0
    for r in 1:rows
        for c in 1:cols
            # Calculate distance from center
            dist_sq = (c - center_c)^2 + (r - center_r)^2
            val = exp(-dist_sq / (2.0 * psf_sigma^2))
            psf[c, r] = val
            psf_sum += val
        end
    end
    
    # Normalize the PSF so it doesn't artificially alter global elevation
    psf ./= psf_sum
    
    # 3. Transform DEM and PSF to Frequency Domain
    # We must ifftshift the PSF so its center aligns with the origin (1,1) for the FFT
    H = fft(ifftshift(psf))
    Y = fft(clean_dem)
    
    # 4. Apply the Wiener Filter Equation
    # W = (H*) / (|H|^2 + 1/SNR)
    W = zeros(Complex{Float64}, cols, rows)
    noise_var = 1.0 / snr
    
    for i in eachindex(H)
        h_val = H[i]
        mag_sq = abs2(h_val)
        W[i] = conj(h_val) / (mag_sq + noise_var)
    end
    
    # Multiply the degraded image spectrum by the Wiener filter
    X_hat = Y .* W
    
    # 5. Inverse FFT back to Spatial Domain
    deconvolved_dem_complex = ifft(X_hat)
    deconvolved_dem = real.(deconvolved_dem_complex)
    
    # 6. Re-apply original NaNs
    for i in eachindex(dem)
        if isnan(dem[i])
            deconvolved_dem[i] = NaN
        end
    end
    
    return deconvolved_dem
end

end # module SensorPhysics
