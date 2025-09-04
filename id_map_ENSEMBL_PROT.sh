# Combine all Ensembl IDs from .txt files into one
cat *.txt | sort | uniq > all_ensembl_ids.txt

# Break into chunks of 500 IDs (UniProt API can handle large batches, but chunking is safer)
split -l 5000 all_ensembl_ids.txt chunk_

for chunk in chunk_*; do
    IDS=$(paste -sd, "$chunk")

    while true; do
        # Submit job
        RESPONSE=$(curl --silent --request POST 'https://rest.uniprot.org/idmapping/run' \
            --form "ids=$IDS" \
            --form 'from="Ensembl_Protein"' \
            --form 'to="UniProtKB"')

        JOB_ID=$(echo "$RESPONSE" | jq -r '.jobId')

        echo "Submitted job for $chunk with JOB_ID: $JOB_ID"

        # Wait for completion or failure
        while true; do
            STATUS=$(curl -s "https://rest.uniprot.org/idmapping/status/$JOB_ID" | jq -r '.jobStatus')
            
            if [[ "$STATUS" == "RUNNING" || "$STATUS" == "NEW" ]]; then
                echo "Waiting for job $JOB_ID to finish..."
                sleep 1
            elif [[ "$STATUS" == "FAILED" || -z "$JOB_ID" ]]; then
                echo "Job $JOB_ID FAILED. Retrying..."
                sleep 2
                break  # Break inner loop to resubmit
            else
                echo "Job $JOB_ID completed with status: $STATUS"
                break 2  # Break both loops (finished successfully)
            fi
        done
    done
results=$(curl -s "https://rest.uniprot.org/idmapping/uniprotkb/results/stream/$JOB_ID?format=tsv")
if [ ! -f ensembl_to_uniprot.tsv ]; then
	echo "$results" | cut -f1,2 > ensembl_to_uniprot.tsv
else
	echo "$results" | tail -n +2 | cut -f1,2 >> ensembl_to_uniprot.tsv
fi
done

# Cleanup
rm chunk_* all_ensembl_ids.txt