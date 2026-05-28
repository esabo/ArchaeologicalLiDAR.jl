using Downloads
using ZipFile

# The URL from the Internet Archive capturing the original ITC server
ARCHIVE_URL = "https://web.archive.org/web/20150919011158/http://www.itc.nl/isprswgIII-3/filtertest/Reference.zip"

# Define where to put the data
DATA_DIR = joinpath(dirname(@__DIR__), "data")
mkpath(DATA_DIR)

ZIP_PATH = joinpath(DATA_DIR, "Reference.zip")

println("Downloading ISPRS Reference Dataset from the Internet Archive...")
println("This may take a minute depending on archive speeds...")
Downloads.download(ARCHIVE_URL, ZIP_PATH)

println("Download complete. Extracting files...")

# Unzip the contents
zarchive = ZipFile.Reader(ZIP_PATH)
for f in zarchive.files
    # Only extract the text files (samp11.txt, samp12.txt, etc.)
    if endswith(f.name, ".txt")
        out_path = joinpath(DATA_DIR, basename(f.name))
        open(out_path, "w") do io
            write(io, read(f))
        end
        println("  Extracted: $(basename(f.name))")
    end
end
close(zarchive)

# Clean up the zip file
rm(ZIP_PATH)
println("\nSuccess! All ISPRS reference files are now in your data/ folder.")