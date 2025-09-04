# Directory containing the STRING interaction files
input_dir="string_links"
output_dir="networks_coo"

mkdir -p "$output_dir"

# Loop over all .txt files in the directory
for file in "$input_dir"/*.txt; do
    echo "Converting $file to COO format..."
    python coo_matrix_interaction.py "$file" "$output_dir"
done

echo "All conversions done!"