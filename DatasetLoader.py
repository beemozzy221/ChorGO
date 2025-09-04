import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.data import Data

class ProteinProcessor:
    def __init__(self, term2idx, num_classes, aa_chars=None):
        if aa_chars is None:
            aa_chars = ['-', 'D', 'G', 'U', 'L', 'N', 'T', 'K', 'H', 'Y',
                        'W', 'C', 'P', 'V', 'S', 'O', 'I', 'E', 'F', 'X',
                        'Q', 'A', 'B', 'Z', 'R', 'M']
        self.aa_chars = aa_chars
        self.char2idx = {ch: i for i, ch in enumerate(aa_chars)}
        self.term2idx = term2idx
        self.num_classes = num_classes

    def one_hot_encode(self, seq: str) -> torch.Tensor:
        """One-hot encode a protein sequence (residue-level)."""
        idxs = [self.char2idx.get(res, self.char2idx['X']) for res in seq]
        idxs = torch.tensor(idxs, dtype=torch.long)
        one_hot = F.one_hot(idxs, num_classes=len(self.aa_chars)).float()
        return one_hot

    def encode_labels(self, go_terms):
        y = torch.zeros(self.num_classes, dtype=torch.float)
        for term in go_terms:
            if term in self.term2idx:
                y[self.term2idx[term]] = 1.0
        return y

class ProteinDataset(Dataset):
    def __init__(self, processor:ProteinProcessor, ndjson_path):
        self.ndjson_path = ndjson_path
        self.offsets = []
        with open(ndjson_path, "r") as f:
            offset = 0
            for line in f:
                if line.strip():
                    sample = json.loads(line)
                    seq = sample.get("pdb_seq", "")
                    seq_len = len(seq)

                    GO_set = set(sample.get("GO_terms", []))
                    if 50 < seq_len < 5000 and not GO_set.isdisjoint(processor.term2idx.keys()):
                        self.offsets.append(offset)
        offset += len(line) + 1

        self.processor = processor

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, idx):
        offset = self.offsets[idx]
        with open(self.ndjson_path, "r") as f:
            f.seek(offset)
            entry = json.loads(f.readline())

        pdb_seq_oh = self.processor.one_hot_encode(entry["pdb_seq"])
        struc_coo = entry["struc_coo"]
        edge_index = torch.tensor([struc_coo["row"], struc_coo["col"]], dtype=torch.long)
        labels_oh = self.processor.encode_labels(entry["GO_terms"])

        data = Data(
            x=pdb_seq_oh,
            edge_index=edge_index,
            seq_embeds=torch.tensor(entry["seq_embeds"], dtype=torch.float),
            net_embeds=torch.tensor(entry["net_embeds"], dtype=torch.float),
        )
        return data, labels_oh
