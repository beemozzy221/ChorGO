# Directory containing the .gz files
input_dir="seq_links"

# Go through each .gz file and extract
for gz_file in "$input_dir"/*.gz; do
    echo "Extracting $gz_file"
    gunzip -f "$gz_file"
done