import json
import os.path
import gemmi
import numpy as np
import pandas as pd
from os.path import join
from Bio.PDB import MMCIFParser
from collections import defaultdict
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist
from SPACEEmbeddings import SPACEEmbeddings

def extract_chain_data(mmcif_file):

    three_to_one = {
        'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E',
        'PHE': 'F', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
        'LYS': 'K', 'LEU': 'L', 'MET': 'M', 'ASN': 'N',
        'PRO': 'P', 'GLN': 'Q', 'ARG': 'R', 'SER': 'S',
        'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
    }

    doc = gemmi.cif.read_file(mmcif_file)
    block = doc.sole_block()
    atom_site = block.find_mmcif_category("_atom_site")

    # collect per chain
    chains = defaultdict(list)

    for row in atom_site:
        label_atom_id   = row["_atom_site.label_atom_id"]
        label_seq_id    = row["_atom_site.label_seq_id"]
        label_comp_id    = row["_atom_site.label_comp_id"]
        auth_asym_id    = row["_atom_site.auth_asym_id"]

        if label_comp_id not in three_to_one:
            continue
        if label_atom_id != "CA":
            continue

        x, y, z = float(row["_atom_site.Cartn_x"]), float(row["_atom_site.Cartn_y"]), float(row["_atom_site.Cartn_z"])
        one_letter = three_to_one[label_comp_id]

        # store with numeric seq_id so we can sort
        if label_seq_id != "?" or label_seq_id != ".":
            label_seq_id = int(label_seq_id)
        else:
            continue  # skip residues with missing seq index

        chains[auth_asym_id].append((label_seq_id, one_letter, (x, y, z)))

    # sort each chain and build dict
    chain_dict = {}
    for chain_id, residues in chains.items():
        residues.sort(key=lambda r: r[0])  # sort by label_seq_id
        seq = "".join(r[1] for r in residues)
        coords = [r[2] for r in residues]
        chain_dict[chain_id] = {"seq": seq, "coords": coords}

    return chain_dict

def read_id_tsv(tsv_file):
    tsv_ = pd.read_csv(tsv_file, sep="\t")
    return tsv_

def parse_calpha_coordinates(cif_path):
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("protein", cif_path)

    ca_coords = []
    for model in structure:
        for chain_ in model:
            for residue in chain_:
                if "CA" in residue:
                    ca_coords.append(residue["CA"].get_coord())
    return np.array(ca_coords)

def build_adjacency_matrix(coords, threshold=8.0):
    dist_matrix = cdist(coords, coords)
    adjacency = (dist_matrix < threshold).astype(int)
    np.fill_diagonal(adjacency, 0)  # remove self-loops
    return adjacency

def convert_to_coo(adj_matrix):
    coo = coo_matrix(adj_matrix)
    return coo

def coo_main(cif_file_path, threshold=8.0):
    print(f"Processing file: {cif_file_path}")

    coo_and_seq_dict = defaultdict()
    chains_and_seq = extract_chain_data(cif_file_path)

    for chain_ in chains_and_seq:
        coords = np.array(chains_and_seq[chain_]["coords"])
        seq = chains_and_seq[chain_]["seq"]
        print(f"Found {len(coords)} CA atoms on Chain: {chain_}")

        adj_matrix = build_adjacency_matrix(coords, threshold=threshold)
        coo_ = convert_to_coo(adj_matrix)
        coo_and_seq_dict[chain_] = {"seq": seq, "coo": coo_}

    return coo_and_seq_dict

def convert_to_regular_json(initial_file, target_file):
    with open(initial_file, "r") as n:
        data_ndjson = [json.loads(line) for line in n if line.strip()]

    # Write as a regular JSON array
    with open(target_file, "w") as m:
        json.dump(data_ndjson, m, indent=2)

def pdb_go_lookup(pdb_go_csv):
    map_ = pd.read_csv(pdb_go_csv)
    pdb_go_dict = defaultdict(lambda: defaultdict(list))

    for _, rows_ in map_.iterrows():
        GO_terms_ = rows_["GO_ID"]
        chain_id = rows_["CHAIN"]
        prot_id = rows_["SP_PRIMARY"]

        pdb_go_dict[prot_id][chain_id].append(GO_terms_)

    return pdb_go_dict

if __name__ == "__main__":
    base_file = os.path.dirname(__file__)
    GO_filepath = "pdb_go_map.csv"
    tsv_filepath = "mapping.tsv"
    structure_file = "mmcif_files"
    json_filepath = 'json_map'
    json_intermediate_filepath = join(base_file, json_filepath, 'JSON_map.ndjson')
    json_final_filepath = join(base_file, json_filepath, 'JSON_map.json')
    space_network_filepath = 'protein.network.embeddings.v12.0.h5'
    space_feature_filepath = 'protein.sequence.embeddings.v12.0.h5'

    space_network_obj = SPACEEmbeddings(space_network_filepath)
    space_feature_obj = SPACEEmbeddings(space_feature_filepath)

    go_lookup = pdb_go_lookup(GO_filepath)
    try:
        os.mkdir(json_filepath)
    except OSError as e:
        print("Error, folder exists")

    with open(json_intermediate_filepath, "a", encoding="utf-8") as f:
        id_frame = read_id_tsv(tsv_filepath)
        for index, rows in id_frame.iterrows():
            if not rows.isna().any(axis=0):

                ensembl_id = rows[0]
                uniprot_id = rows[1]
                pdb_id = rows[2].lower()
                taxon_id = rows[3]

                if uniprot_id in go_lookup:
                    print(f"Seeking PDB: {pdb_id}")
                    pdb_file = pdb_id + '.cif'
                    if pdb_file in os.listdir(join(base_file, structure_file)):
                        pass
                    else:
                        pdb_file = pdb_id.upper() + '.cif'
                        if pdb_file in os.listdir(join(base_file, structure_file)):
                            print("PDB ID capitalzied")
                        else:
                            print("PDB file not found. Bad processing!!")
                            break

                    pdb_chain_seq = coo_main(join(base_file, structure_file, pdb_file))

                    for chain in pdb_chain_seq:
                        if chain in go_lookup[uniprot_id]:
                            GO_terms = go_lookup[uniprot_id][chain]
                            pdb_seq = pdb_chain_seq[chain]["seq"]
                            space_feature_obj.load_species(str(taxon_id))
                            space_network_obj.load_species(str(taxon_id))

                            struc_dict = {
                                "data": pdb_chain_seq[chain]["coo"].data.astype(float).tolist(),
                                "row": pdb_chain_seq[chain]["coo"].row.tolist(),
                                "col": pdb_chain_seq[chain]["coo"].col.tolist(),
                                "shape": pdb_chain_seq[chain]["coo"].shape
                            }
                            seq_emb = list(space_feature_obj.get_embedding(str(ensembl_id)).astype("float"))
                            net_emb = list(space_network_obj.get_embedding(str(ensembl_id)).astype("float"))
                            data = {"ensembl_id": ensembl_id, "uniprot_id": uniprot_id,
                                    "pdb_id": pdb_id, "chain_id": chain, "taxon_id": taxon_id,
                                    "net_embeds": net_emb, "seq_embeds": seq_emb, "struc_coo": struc_dict,
                                    "pdb_seq": pdb_seq, "GO_terms": GO_terms}
                            json.dump(data, f)
                            f.write("\n")
                        else:
                            print(f"No function annotation for Chain {chain}")

                else:
                    ensembl_id = rows[0]
                    uniprot_id = rows[1]
                    pdb_id = rows[2].lower()
                    taxon_id = rows[3]

                    print(f"Seeking PDB: {pdb_id}")
                    pdb_file = pdb_id + '.cif'
                    if pdb_file in os.listdir(join(base_file, structure_file)):
                        pass
                    else:
                        pdb_file = pdb_id.upper() + '.cif'
                        if pdb_file in os.listdir(join(base_file, structure_file)):
                            print("PDB ID capitalzied")
                        else:
                            print("PDB file not found. Bad processing!!")
                            break

                    pdb_chain_seq = coo_main(join(base_file, structure_file, pdb_file))
                    for chain in pdb_chain_seq:
                        if chain in go_lookup[uniprot_id]:
                            GO_terms = go_lookup[uniprot_id][chain]
                            pdb_seq = pdb_chain_seq[chain]["seq"]
                            space_feature_obj.load_species(str(taxon_id))
                            space_network_obj.load_species(str(taxon_id))

                            struc_dict = {
                                "data": pdb_chain_seq[chain]["coo"].data.astype(float).tolist(),
                                "row": pdb_chain_seq[chain]["coo"].row.tolist(),
                                "col": pdb_chain_seq[chain]["coo"].col.tolist(),
                                "shape": pdb_chain_seq[chain]["coo"].shape
                            }
                            seq_emb = list(space_feature_obj.get_embedding(str(uniprot_id)).astype("float"))
                            net_emb = list(space_network_obj.get_embedding(str(uniprot_id)).astype("float"))
                            data = {"ensembl_id": None, "uniprot_id": uniprot_id,
                                    "pdb_id": pdb_id, "chain_id": chain, "taxon_id": taxon_id,
                                    "net_embeds": net_emb, "seq_embeds": seq_emb,
                                    "struc_coo": struc_dict, "pdb_seq": pdb_seq, "GO_terms": GO_terms}
                            json.dump(data, f)
                            f.write("\n")
                        else:
                            print(f'No annotation for the Chain {chain}')
            else:
                print("Unfortunate incident! Functionally not annotated! Maybe use for Prediction?")

    space_feature_obj.close()
    space_network_obj.close()
