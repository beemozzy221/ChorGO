import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import time
import functools
import argparse
import os.path
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import torch.distributed as dist
from typing import Union
from GOLabelsHierarchy import GOLabels
from ClassifierModel import ProteinModel
from GOClassifier import HierarchicalGOModel
from torch_geometric.loader import DataLoader
from torch.utils.data import DistributedSampler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from DatasetLoader import ProteinDataset, ProteinProcessor
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy


def parse_args():
    parser = argparse.ArgumentParser(description="Protein model training")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--goc_dims", type=int, default=128, help="Number of nodes for base classifier")

    return parser.parse_args()


def to_scalar(x: Union[torch.Tensor, float, int]) -> float:
    if isinstance(x, torch.Tensor):
        return x.item()
    else:
        return float(x)


def train_model(model_, train_loader_, val_loader_, num_epochs_, scaler_, optimizer_, criterion_,
                device_):
    # Store metrics
    history_ = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "train_auc_micro": [], "train_auc_macro": [],
        "val_auc_micro": [], "val_auc_macro": [],
        "train_auprc_micro": [], "train_auprc_macro": [],
        "val_auprc_micro": [], "val_auprc_macro": [],
        "train_f1_micro": [], "train_f1_macro": [],
        "val_f1_micro": [], "val_f1_macro": []
    }

    for epoch in range(1, num_epochs_ + 1):
        # Clear memory at start of epoch
        torch.cuda.empty_cache()

        # ---- Training ----
        model_.train()
        total_loss, correct, total = 0, 0, 0
        all_labels, all_probs, all_preds = [], [], []

        for batch_idx, (batch, labels) in enumerate(train_loader_):
            start_time = time.time()
            batch = batch.to(device_)
            labels = labels.to(device_).float()

            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model_(batch)
                loss = criterion_(out, labels)

            scaler_.scale(loss).backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            # scaler_.unscale_(optimizer_)

            scaler_.step(optimizer_)
            scaler_.update()
            optimizer_.zero_grad()

            probs = torch.sigmoid(out).detach()
            preds = (probs > 0.5).float()

            total_loss += loss.item() * labels.numel()
            correct += (preds == labels).sum().item()
            total += labels.numel()  # total elements for accuracy

            all_labels.append(labels.detach().cpu())
            all_probs.append(probs.detach().cpu())
            all_preds.append(preds.detach().cpu())

            elapsed = time.time() - start_time
            if dist.is_initialized() and dist.get_rank() == 0:
                print(
                    f"Batch {batch_idx} Accuracy: {correct / labels.numel()} | Loss: {loss.item()} | Time: {elapsed:.3f}s",
                    flush=True)

            # Clear references to free memory
            del batch, labels, out, loss, probs, preds
            if batch_idx % 10 == 0:
                torch.cuda.empty_cache()

        all_labels = torch.cat(all_labels).numpy()
        all_probs = torch.cat(all_probs).numpy()
        all_preds = torch.cat(all_preds).numpy()

        train_loss = total_loss / total
        train_acc = correct / total

        # Metrics with micro & macro
        try:
            train_auc_micro = roc_auc_score(all_labels, all_probs, average="micro")
            train_auc_macro = roc_auc_score(all_labels, all_probs, average="macro")
            train_auprc_micro = average_precision_score(all_labels, all_probs, average="micro")
            train_auprc_macro = average_precision_score(all_labels, all_probs, average="macro")
        except:
            train_auc_micro = train_auc_macro = 0
            train_auprc_micro = train_auprc_macro = 0

        train_f1_micro = f1_score(all_labels, all_preds, average="micro", zero_division=0)
        train_f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)

        # ---- Validation ----
        model_.eval()
        total_val_loss, val_correct, val_total = 0, 0, 0
        val_labels_all, val_probs_all, val_preds_all = [], [], []

        with torch.no_grad():
            for val_batch_idx, (val_batch, val_labels) in enumerate(val_loader_):
                start_time = time.time()
                val_batch = val_batch.to(device_)
                val_labels = val_labels.to(device_).float()

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    val_out = model_(val_batch)
                    loss = criterion_(val_out, val_labels)

                probs = torch.sigmoid(val_out)
                preds = (probs > 0.5).float()

                total_val_loss += loss.item() * val_labels.numel()
                val_correct += (preds == val_labels).sum().item()
                val_total += val_labels.numel()

                val_labels_all.append(val_labels.detach().cpu())
                val_probs_all.append(probs.detach().cpu())
                val_preds_all.append(preds.detach().cpu())

                elapsed = time.time() - start_time
                if dist.is_initialized() and dist.get_rank() == 0:
                    print(
                        f"Validation Batch {val_batch_idx} Accuracy: {val_correct / val_labels.numel()} | Loss: {loss.item()} | Time: {elapsed:.3f}s",
                        flush=True)

                del val_batch, val_labels, val_out, loss, probs, preds
                if val_batch_idx % 10 == 0:
                    torch.cuda.empty_cache()

        val_labels_all = torch.cat(val_labels_all).numpy()
        val_probs_all = torch.cat(val_probs_all).numpy()
        val_preds_all = torch.cat(val_preds_all).numpy()

        val_loss = total_val_loss / val_total
        val_acc = val_correct / val_total

        try:
            val_auc_micro = roc_auc_score(val_labels_all, val_probs_all, average="micro")
            val_auc_macro = roc_auc_score(val_labels_all, val_probs_all, average="macro")
            val_auprc_micro = average_precision_score(val_labels_all, val_probs_all, average="micro")
            val_auprc_macro = average_precision_score(val_labels_all, val_probs_all, average="macro")
        except:
            val_auc_micro = val_auc_macro = 0
            val_auprc_micro = val_auprc_macro = 0

        val_f1_micro = f1_score(val_labels_all, val_preds_all, average="micro", zero_division=0)
        val_f1_macro = f1_score(val_labels_all, val_preds_all, average="macro", zero_division=0)

        # Save history
        if dist.is_initialized() and dist.get_rank() == 0:
            history_["train_loss"].append(to_scalar(train_loss))
            history_["val_loss"].append(to_scalar(val_loss))
            history_["train_acc"].append(to_scalar(train_acc))
            history_["val_acc"].append(to_scalar(val_acc))
            history_["train_auc_micro"].append(to_scalar(train_auc_micro))
            history_["train_auc_macro"].append(to_scalar(train_auc_macro))
            history_["val_auc_micro"].append(to_scalar(val_auc_micro))
            history_["val_auc_macro"].append(to_scalar(val_auc_macro))
            history_["train_auprc_micro"].append(to_scalar(train_auprc_micro))
            history_["train_auprc_macro"].append(to_scalar(train_auprc_macro))
            history_["val_auprc_micro"].append(to_scalar(val_auprc_micro))
            history_["val_auprc_macro"].append(to_scalar(val_auprc_macro))
            history_["train_f1_micro"].append(to_scalar(train_f1_micro))
            history_["train_f1_macro"].append(to_scalar(train_f1_macro))
            history_["val_f1_micro"].append(to_scalar(val_f1_micro))
            history_["val_f1_macro"].append(to_scalar(val_f1_macro))

        if dist.is_initialized() and dist.get_rank() == 0:
            print(f"Epoch {epoch:02d} | "
                  f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, "
                  f"AUC (micro/macro): {train_auc_micro:.4f}/{train_auc_macro:.4f}, "
                  f"AUPRC (micro/macro): {train_auprc_micro:.4f}/{train_auprc_macro:.4f}, "
                  f"F1 (micro/macro): {train_f1_micro:.4f}/{train_f1_macro:.4f} | "
                  f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, "
                  f"AUC (micro/macro): {val_auc_micro:.4f}/{val_auc_macro:.4f}, "
                  f"AUPRC (micro/macro): {val_auprc_micro:.4f}/{val_auprc_macro:.4f}, "
                  f"F1 (micro/macro): {val_f1_micro:.4f}/{val_f1_macro:.4f}")

        # Clear memory at end of epoch
        torch.cuda.empty_cache()

    if dist.is_initialized() and dist.get_rank() == 0:
        return model_, history_
    else:
        return model_


def main_worker(classifier_: HierarchicalGOModel, train_dataset_, val_dataset_, args_, lr=1e-3):
    # 1. Init process group
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])

    torch.cuda.set_device(local_rank)
    device_ = torch.device("cuda", local_rank)
    auto_wrap_policy = functools.partial(size_based_auto_wrap_policy, min_num_params=1e3)

    # 3. Wrap with DistributedSampler
    train_sampler = DistributedSampler(train_dataset_,
                                       num_replicas=world_size, rank=rank,
                                       shuffle=True)
    val_sampler = DistributedSampler(val_dataset_,
                                     num_replicas=world_size, rank=rank,
                                     shuffle=False)
    # 4. DataLoaders
    train_loader = DataLoader(train_dataset_, batch_size=args_.batch_size,
                              sampler=train_sampler, num_workers=6,
                              pin_memory=True)
    val_loader = DataLoader(val_dataset_, batch_size=args_.batch_size,
                            sampler=val_sampler, num_workers=6,
                            pin_memory=True)

    # Initialize the model *inside* the worker
    model = ProteinModel(seq_dim=1024, net_dim=512, hidden_dim=128, graph_hidden=64,
                         go_connector_dims=args_.goc_dims, classifier=classifier_)
    mp_policy = MixedPrecision(param_dtype=torch.float16,
                               reduce_dtype=torch.float16,
                               buffer_dtype=torch.float16)
    model = model.to(device_)
    model = FSDP(model, auto_wrap_policy=auto_wrap_policy, mixed_precision=mp_policy)

    # Training loop
    # Loss + optimizer
    scaler = torch.amp.GradScaler()
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model_returns = train_model(model, criterion_=criterion, scaler_=scaler, optimizer_=optimizer,
                                train_loader_=train_loader,
                                val_loader_=val_loader, num_epochs_=args_.epochs, device_=device_)

    dist.destroy_process_group()

    if not isinstance(model_returns, FSDP):
        return model_returns[1]
    else:
        return None


if __name__ == "__main__":
    base_name = os.path.dirname(__file__)
    go_graph = "pdb_go_graph.json"
    train_ndjson = "JSON_map.ndjson"
    test_ndjson = "JSON_map.ndjson"

    # Parse cmd args
    args = parse_args()
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"GOC dimensions: {args.goc_dims}")

    # Labels Dictionary and Graph
    pdb_go_grh = GOLabels.return_load_graph(go_graph)
    pdb_go_grh = dict(sorted(pdb_go_grh.items()))

    # Collect all unique GO terms
    all_terms = sorted(pdb_go_grh.keys())
    term2idx = {term: i for i, term in enumerate(all_terms)}
    idx2term = {i: term for term, i in term2idx.items()}
    num_classes = len(term2idx)

    # Create datasets and models
    processor = ProteinProcessor(term2idx, num_classes)
    classifier = HierarchicalGOModel(pdb_go_grh, args.goc_dims)
    train_dataset = ProteinDataset(processor, train_ndjson)
    val_dataset = ProteinDataset(processor, test_ndjson)

    history = main_worker(classifier_=classifier, train_dataset_=train_dataset,
                          val_dataset_=val_dataset, args_=args)

    if history is not None:
        os.makedirs("metrics", exist_ok=True)
        epochs = range(1, args.epochs + 1)
        plt.figure(figsize=(16, 12))

        for metric, ylabel in [
            ("loss", "Loss"),
            ("acc", "Accuracy"),
            ("auc_micro", "AUROC (micro)"),
            ("auc_macro", "AUROC (macro)"),
            ("auprc_micro", "AUPRC (micro)"),
            ("auprc_macro", "AUPRC (macro)"),
            ("f1_micro", "F1 (micro)"),
            ("f1_macro", "F1 (macro)")
        ]:
            plt.figure(figsize=(8, 6))
            plt.plot(epochs, history[f"train_{metric}"], label="Train")
            plt.plot(epochs, history[f"val_{metric}"], label="Validation")
            plt.title(ylabel)
            plt.xlabel("Epochs")
            plt.ylabel(ylabel)
            plt.legend()
            plt.tight_layout()

            # Save each figure separately
            filename = os.path.join("metrics", f"{metric}_plot.png")
            plt.savefig(filename)
            print(f"Saved {filename}")
            plt.close()