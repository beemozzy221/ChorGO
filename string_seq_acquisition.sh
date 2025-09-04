# Path to your TSV file
tsv_file="chordata_species.tsv"

# Output directory (create it if it doesn't exist)
output_dir="seq_links"
mkdir -p "$output_dir"

# Loop through taxon IDs (skip header)
tail -n +2 "$tsv_file" | cut -f1 | while read -r taxid; do
    url="https://stringdb-static.org/download/protein.sequences.v12.0/${taxid}.protein.sequences.v12.0.fa.gz"
	echo "Downloading $url"
    wget --no-check-certificate -P "$output_dir" "$url"
	
done

