# Set paths
CIF_DIR="./mmcif_files"           # Directory containing mmCIF files
OUTPUT_DIR="./contact_map_coo"         # Directory to store outputs
PYTHON_SCRIPT="mmcif_to_coo.py"  # Python script filename

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

# Loop through all .cif and .mmcif files
for cif_file in "$CIF_DIR"/*.cif; do
	filename=$(basename "$cif_file")
	base_name="${filename%.cif}"
	base_name="${base_name%.mmcif}"
	echo "Base name: $base_name"

    # Run the Python script and redirect output
	python "$PYTHON_SCRIPT" "$cif_file" "$OUTPUT_DIR"
done

echo "Batch processing complete. Output saved in $OUTPUT_DIR"
