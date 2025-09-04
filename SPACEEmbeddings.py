import h5py

class SPACEEmbeddings:
    def __init__(self, filename):
        self.f = h5py.File(filename, 'r')
        self.proteins = None
        self.embeddings = None
        self.protein_to_idx = None

    def load_species(self, species_id, strip_prefix=True):
        # Decode byte strings first
        proteins_raw = self.f['species'][species_id]['proteins'][:]
        proteins = [p.decode('utf-8') for p in proteins_raw]

        # Optionally remove "taxon_id." prefix
        if strip_prefix:
            proteins = [p.split('.', 1)[1] if '.' in p else p for p in proteins]

        self.proteins = proteins

        # Load embeddings
        self.embeddings = self.f['species'][species_id]['embeddings'][:]

        # Build fast lookup dictionary
        self.protein_to_idx = {p: i for i, p in enumerate(self.proteins)}

    def get_embedding(self, protein_id):
        idx = self.protein_to_idx.get(protein_id)
        if idx is None:
            raise KeyError(f"Protein {protein_id} not found in loaded species.")
        return self.embeddings[idx]

    def close(self):
        self.f.close()

# === Example usage ===
species = '10090'  # Brewer's yeast
ensembl_id = 'ENSMUSP00000023087'

# Network embeddings
net_file = 'protein.network.embeddings.v12.0.h5'
net_emb = SPACEEmbeddings(net_file)
net_emb.load_species(species)
print("Network embedding shape:", net_emb.get_embedding(ensembl_id).shape)
net_emb.close()

# Sequence embeddings
seq_file = 'protein.sequence.embeddings.v12.0.h5'
seq_emb = SPACEEmbeddings(seq_file)
seq_emb.load_species(species)
print("Sequence embedding shape:", seq_emb.get_embedding(ensembl_id).shape)
seq_emb.close()
