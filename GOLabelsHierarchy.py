import os
import json
import pandas as pd
from itertools import chain
from os.path import join as pjoin
from collections import defaultdict

class GOLabels:
    def __init__(self, pdb_go_csv, parent_go_filepath, pdb_prot_map):
        self.parent_go_filepath = parent_go_filepath
        self.pdb_go_annot = pdb_go_csv
        self.pdb_prot_map = pdb_prot_map
        self.parent_go_graph = None
        self.model_go_graph = None

    def has_parent(self, term):
        return bool(self.parent_go_graph.get(term, []))

    def pdb_go_map(self):
        df = pd.read_csv(self.pdb_go_annot)
        df_prot = pd.read_csv(self.pdb_prot_map, sep="\t")

        model_pdb_ids = set(df_prot["PDB"])
        target_pdb_go_map = defaultdict(list)

        for _, rows in df.iterrows():
            if rows["PDB"] in model_pdb_ids:
                target_pdb_go_map[rows["PDB"]].append(rows["GO_ID"])

        return target_pdb_go_map

    def parent_go_grapher(self):
        parent_to_children = defaultdict(set)
        child_to_parents = defaultdict(set)

        with open(self.parent_go_filepath, "r", encoding="utf-8") as f:
            current_term = None
            for line in f:
                line = line.strip()

                # New term section
                if line == "[Term]":
                    current_term = None

                elif line.startswith("id:"):
                    current_term = line.split("id:")[1].strip()

                elif line.startswith("is_a:") and current_term:
                    parent = line.split("is_a:")[1].split("!")[0].strip()
                    parent_to_children[parent].add(current_term)
                    child_to_parents[current_term].add(parent)

                elif line.startswith("relationship:") and current_term:
                    parts = line.split()
                    if len(parts) >= 3:
                        relation = parts[1]
                        parent = parts[2]
                        # include "regulates", "positively_regulates", "negatively_regulates"
                        if relation in {"regulates", "positively_regulates", "negatively_regulates", "part_of"}:
                            parent_to_children[parent].add(current_term)
                            child_to_parents[current_term].add(parent)

        self.parent_go_graph = dict(child_to_parents)

    def model_go_grapher(self):
        target_GOs = set(list(chain.from_iterable(self.pdb_go_map().values())))
        model_go_graph = defaultdict(list)

        def recurse_parent(term):

            if not self.has_parent(term):
                model_go_graph[term] = []
                return

            for parent in self.parent_go_graph[term]:
                if parent not in model_go_graph[term]:
                    model_go_graph[term].append(parent)

                if self.has_parent(parent):
                    recurse_parent(parent)

        for terms in target_GOs:
            terms = str(terms)
            if not terms.startswith("GO:"):
                if not terms.startswith("GO"):
                    terms += "GO" + terms
                terms = terms.replace("GO", "GO:")

            recurse_parent(terms)

        self.model_go_graph = model_go_graph

    @classmethod
    def pdb_go_map_stat(cls, pdb_go_csv, pdb_prot_map):
        df = pd.read_csv(pdb_go_csv)
        df_prot = pd.read_csv(pdb_prot_map, sep="\t")

        model_pdb_ids = set(df_prot["PDB"])
        target_pdb_go_map = defaultdict(list)

        for _, rows in df.iterrows():
            if rows["PDB"] in model_pdb_ids:
                target_pdb_go_map[rows["PDB"]].append(rows["GO_ID"])

        return target_pdb_go_map

    @classmethod
    def return_load_graph(cls, json_file):
        with open(json_file, 'r') as G:
            loaded_G = defaultdict(list, json.load(G))

        return loaded_G

    @classmethod
    def get_descendants(cls, graph, parent_GO):
        """
        graph: dict where key=child, value=list of parents
        parent_GO: the parent term whose descendants we want
        """
        descendants = {parent_GO: graph.get(parent_GO, [])}

        parent_to_children = {}
        for child, parents in graph.items():
            for parent in parents:
                parent_to_children.setdefault(parent, []).append(child)

        def dfs(parent_):
            children = parent_to_children.get(parent_, [])
            for child_ in children:
                if child_ not in descendants:
                    descendants[child_] = graph[child_]
                    dfs(child_)

        dfs(parent_GO)
        return descendants




