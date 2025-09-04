import json
import torch
import torch.nn as nn
import torch.nn.functional as F

class GOClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 2)
        self.fc2 = nn.Linear(2, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class HierarchicalGOModel(nn.Module):
    def __init__(self, go_graph, base_input_dim):
        super().__init__()
        self.go_graph = go_graph
        self.classifiers = nn.ModuleDict()
        self.fc1_outputs = {}

        for go_term in go_graph:
            # Input includes protein features + parent fc1 outputs
            num_parents = len(go_graph[go_term])
            input_dim = base_input_dim + 2 * num_parents
            self.classifiers[go_term] = GOClassifier(input_dim)

    def forward(self, protein_embedding):
        cache_fc1_outputs = {}
        cache_final_outputs = {}

        def forward_term(term, visited=None):
            if visited is None:
                visited = set()

            if term in cache_final_outputs:
                return cache_final_outputs[term]
            if term in visited:
                raise RuntimeError(f"Cycle detected at {term}")

            visited.add(term)

            parent_outputs = []
            for parent in self.go_graph[term]:
                _ = forward_term(parent)
                parent_outputs.append(cache_fc1_outputs[parent])

            if parent_outputs:
                parent_concat = torch.cat(parent_outputs, dim=-1)
                input_vec = torch.cat([protein_embedding, parent_concat], dim=-1)
            else:
                input_vec = protein_embedding

            x = F.relu(self.classifiers[term].fc1(input_vec))
            cache_fc1_outputs[term] = x
            out = self.classifiers[term].fc2(x)

            # Merge with children if applicable
            #child_terms = [k for k, v in self.go_graph.items() if term in v]
            #child_outputs = [forward_term(child) for child in child_terms]
            #if child_outputs:
                #out = torch.max(torch.stack([out] + child_outputs), dim=0)[0]

            cache_final_outputs[term] = out
            visited.remove(term)

            return out

        # Forward pass for all leaf terms
        _ = [forward_term(term) for term in self.go_graph]
        fin_outputs = [self.enforce_hierarchy(cache_final_outputs)]
        return torch.cat(fin_outputs, dim=-1)

    def enforce_hierarchy(self, parent_outputs):
        """
        Enforce parent ≥ child by pushing constraints top-down.
        outputs: dict of model outputs
        go_graph: dict {term: [parents]}
        """
        # Build child adjacency for quick lookup
        parent_to_children = {}
        for child, parents in self.go_graph.items():
            for p in parents:
                parent_to_children.setdefault(p, []).append(child)

        # Traverse from parents downward
        def dfs(parent):
            if parent not in parent_to_children:
                return
            for _child in parent_to_children[parent]:
                # clip child output to not exceed parent
                parent_outputs[_child] = torch.min(parent_outputs[_child], parent_outputs[parent])
                dfs(_child)

        # Run DFS from all roots (nodes with no parents)
        roots = [t for t, parents in self.go_graph.items() if not parents]
        for r in roots:
            dfs(r)

        fin_outputs = [probs for _, probs in sorted(parent_outputs.items())]
        return torch.cat(fin_outputs, dim=1).float()

    def has_children(self, term):
        return any(term in parents for parents in self.go_graph.values())

if __name__ == "__main__":

    #FOR DEBUGGING PURPOSES!!!!!!!!

    # Dummy GO graph (acyclic)
    '''go_graph = {
        "A": [],          # root
        "B": ["A"],       # child of A
        "C": ["A"],       # child of A
        "D": ["B", "C"],
    }'''
    path = "pdb_go_graph.json"
    with open(path, "r") as f:
        go_graph = json.load(f)

    model = HierarchicalGOModel(go_graph, 4)

    protein_embedding = torch.randn(4, 4)

    out = model(protein_embedding)
    print("Final output shape:", out.shape)
    print("Final output values:", out)

    with open("pdb_go_graph.json", "r") as f:
        child_parent = json.load(f)  # {child_GO: parent_GO}

    go2idx = {go: i for i, go in enumerate(sorted(child_parent))}

    children = []
    parents = []
    for child, parent in child_parent.items():
        if child not in go2idx:
            continue

        if isinstance(parent, list):  # multiple parents
            for p in parent:
                if p in go2idx:
                    children.append(go2idx[child])
                    parents.append(go2idx[p])
        else:  # single parent
            if parent in go2idx:
                children.append(go2idx[child])
                parents.append(go2idx[parent])
    children = torch.tensor(children, dtype=torch.long)
    parents = torch.tensor(parents, dtype=torch.long)

    # --- Gather child and parent values ---
    child_vals = out[:, children]  # shape [N, num_edges]
    parent_vals = out[:, parents]  # shape [N, num_edges]

    # --- Check condition (child <= parent) ---
    ok_mask = child_vals <= parent_vals  # shape [N, num_edges], bool

    # ✅ Row-wise validity (True if all edges satisfied for that row)
    row_valid = ok_mask.all(dim=1)  # shape [N]

    # ✅ Global validity (True if *every* edge in *every* row is satisfied)
    all_valid = ok_mask.all()

    print("Row-wise validity:", row_valid)
    print("Global validity:", all_valid.item())