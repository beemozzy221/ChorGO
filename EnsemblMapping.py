import os
import h5py
import pandas as pd
from os.path import join as pjoin
from collections import defaultdict

network_file = 'protein.network.embeddings.v12.0.h5'
sequence_file = 'protein.sequence.embeddings.v12.0.h5'
chordata_file_path = 'chordata_species.tsv'
ensembl_prot_file = 'ensembl_to_uniprot.tsv'
pdb_prot_file = 'pdb_chain_uniprot.csv'
pdb_struc_folder = 'mmcif_files'
final_mapping  = 'mapping.tsv'

mmcif_files = os.listdir(pjoin(os.path.dirname(__file__), pdb_struc_folder))
mmcif_files = {f.lower().replace('.cif', '') for f in mmcif_files}
chordata_file = pd.read_csv(chordata_file_path, sep="\t")
ensembl_prot_map = pd.read_csv(ensembl_prot_file, sep="\t")
pdb_prot_map = pd.read_csv(pdb_prot_file)
chordata_ids = list(chordata_file["#taxon_id"])
ens_prot_lookup = pd.Series(ensembl_prot_map["Entry"].values, index=ensembl_prot_map["From"]).to_dict()
pdb_prot_lookup = pd.Series(pdb_prot_map["SP_PRIMARY"].values, index=pdb_prot_map["PDB"]).to_dict()

pdb_prot_lookupf = defaultdict(list)
for idx, val in pdb_prot_lookup.items():
    pdb_prot_lookupf[val].append(idx)
map_ = []

with h5py.File(network_file, 'r') as N, h5py.File(sequence_file, 'r') as S:
    meta_keys = N['metadata'].attrs.keys()
    for key in meta_keys:
        print(key, N['metadata'].attrs[key])
    for specie in chordata_ids:
        specie = str(specie)
        embeddings = N["species"][specie]['embeddings'][:]
        proteins_specie = N["species"][specie]['proteins'][:]

        # protein names are stored as bytes, convert them to strings
        proteins_specie = [p.decode('utf-8') for p in proteins_specie]

        for proteins in proteins_specie:
            taxon_id, prot_id = proteins.split('.')
            if prot_id.startswith('ENS'):
                try:
                    ensembl_id = prot_id
                    uniprot_id = ens_prot_lookup[prot_id]

                    pdb_matches = pdb_prot_lookupf[uniprot_id]
                    if pdb_matches:
                        for pdb_id in pdb_matches:
                            if pdb_id.lower() in mmcif_files:
                                proteins_map = [ensembl_id, uniprot_id,
                                            pdb_id.lower(),
                                            taxon_id]

                                map_.append(proteins_map)
                                print("Perfect mapping!")
                            else:
                                print("PDB file not found on structure folder.")
                                continue
                    else:
                        print("ENSEMBL ID present. No PDB mapping, skipping ID.")
                        continue
                except Exception as e:
                    print("ENSEMBL ID cannot be mapped to UniProt, skipping ID.")
                    continue
            else:

                pdb_matches = pdb_prot_lookupf[prot_id]
                if pdb_matches:
                    for pdb_id in pdb_matches:
                        if pdb_id.lower() in mmcif_files:
                            proteins_map = ["NULL", prot_id,
                                            pdb_id.lower(),
                                            taxon_id]

                            map_.append(proteins_map)
                            print("Successful mapping!")
                        else:
                            print("PDB file not found on structure folder.")
                            continue
                else:
                    print("No PDB mapping, skipping ID.")
                    continue

            print(f"-----------------Currently mapped IDs: {len(map_)}-----------------")

print(f"Mapped IDs: {len(map_)}")
map_.insert(0, ['ENSEMBL', 'UniProt', 'PDB', 'TaxonID'])
with open(final_mapping, "w", encoding="utf-8") as f:
    for row in map_:
        f.write("\t".join(map(str, row)) + "\n")


