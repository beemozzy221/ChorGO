# Path to your TSV file
tsv_file="test_string.tsv"

# Output directory (create it if it doesn't exist)
output_dir="string_links"
mkdir -p "$output_dir"

# Loop through taxon IDs (skip header)
tail -n +2 "$tsv_file" | cut -f1 | while read -r taxid; do
    url="https://stringdb-static.org/download/protein.links.v12.0/${taxid}.protein.links.v12.0.txt.gz"
    echo "Downloading $url"
    wget --no-check-certificate -P "$output_dir" "$url"
	
done

