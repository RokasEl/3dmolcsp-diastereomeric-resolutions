"""
Modified from the original file to train the model for diastereomeric resolutions.
Date: 2022-11-23 11:29:36
LastEditors: yuhhong
LastEditTime: 2022-12-12 12:57:28
"""

import argparse
from typing import Literal
import numpy as np
import pandas as pd
import pickle
import pathlib
from tqdm import tqdm
import yaml

import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import (
    DataLoader,
    WeightedRandomSampler,
    StackDataset,
    TensorDataset,
    random_split,
)
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import MultiStepLR

from rdkit import Chem

# suppress rdkit warning
from rdkit import RDLogger


from sklearn.metrics import roc_auc_score, accuracy_score

from dataset import DiastereomericResolutionDataset
from model import MolNet_Diastereomeric_resolutions
from utils import set_seed

RDLogger.DisableLog("rdApp.*")


def canonicalize_smiles(smiles: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


SOLVENT_MAP = {
    "MeCN": "CC#N",
    "EtOH": "CCO",
    "IPA": "CC(O)C",
    "Acetone": "CC(=O)C",
    "THF": "O1CCCC1",
    "EtOAc": "CC(=O)OCC",
    "MeOH": "CO",
    "EtOH/H2O 10:1": "CCO",
    "MeCN/H2O 10:1": "CC#N",
    "MEK": "CC(=O)CC",
    "DCE": "ClCCCl",
    "Toluene": "c1ccccc1C",
    "iPrOAc": "CC(=O)OC(C)C",
    "tBME": "COC(C)C",
    "2,2,2-TRIFLUOROETHANOL": "FC(F)(F)CO",
    "MeCN/H2O 9:1": "CC#N",
    "Water": "O",
    "DMF": "C(=O)N(C)C",
    "Cyclopentylmethylether": "C1CCCC1OC",
    "n-BuOH": "CCCCO",
    "EtCN (Propyronitrile)": "CCC#N",
    "Benzonitrile": "c1ccccc1C#N",
    "Me-THP": "O1CCC(C)CC1",
    "t-AmOH": "CC(C)(C)O",
    "DIPE": "CC(C)OC(C)C",
    "H2O": "O",
    "ipa": "CC(C)O",
    "CC(C)=O": "CC(C)=O",
    "CCOC(C)=O": "CCOC(C)=O",
    "CC(=O)OC(C)C": "CC(=O)OC(C)C",
    "COC(C)(C)C": "COC(C)(C)C",
    "OCC(F)(F)F": "OCC(F)(F)F",
    "COC1CCCC1": "COC1CCCC1",
    "CCC#N": "CCC#N",
    "N#Cc1ccccc1": "N#Cc1ccccc1",
    "4-MeTHP": "O1CCC(C)CC1",
    "tAMOH": "CC(C)(C)O",
    "CC(C)OC(C)C": "CC(C)OC(C)C",
    "ClCCl": "ClCCl",
}
UNIQUE_SOLVENT_VALUES = {smi for smi in SOLVENT_MAP.values()}
SOLVENT_ENCODING = {smi: i for i, smi in enumerate(UNIQUE_SOLVENT_VALUES)}


def solvent_to_onehot(solvent: str) -> torch.Tensor:
    if pd.isnull(solvent):
        return torch.zeros(len(SOLVENT_ENCODING))
    smi = SOLVENT_MAP[solvent]
    idx = SOLVENT_ENCODING[smi]
    onehot = torch.zeros(len(SOLVENT_ENCODING))
    onehot[idx] = 1
    return onehot


def get_solvent_encoding(df: pd.DataFrame) -> torch.Tensor:
    solv1_onehot = torch.stack([solvent_to_onehot(solv) for solv in df["solvent_1"]])
    solv2_onehot = torch.stack([solvent_to_onehot(solv) for solv in df["solvent_2"]])
    solv_1_fraction = torch.tensor(df["solvent_1_frac"].values).unsqueeze(-1)
    return solv1_onehot * solv_1_fraction + solv2_onehot * (1 - solv_1_fraction)


def transform_regression_to_classification_torch(
    regression_values: torch.Tensor,
) -> torch.Tensor:
    """Transforms regression values to classification classes (0, 1, 2)."""
    classification_values = torch.ones_like(regression_values) * 2
    classification_values[regression_values < 0.66] = 1
    classification_values[regression_values <= 0.33] = 0
    return classification_values


def calculate_classifier_weights_torch(
    experimental_classes: torch.Tensor,
) -> torch.Tensor:
    """Calculates inverse probability weights for classification."""
    class_counts = torch.bincount(experimental_classes)
    weights = (
        1.0 / class_counts[experimental_classes]
    )  # Directly index with class labels
    return weights


def generate_sample_weights(
    experimental_values: torch.Tensor, mode: Literal["classification", "regression"]
) -> torch.Tensor:
    """Generates weights based on mode (classification or regression)."""
    values = experimental_values.flatten()
    if mode == "classification":
        return calculate_classifier_weights_torch(values.long())
    elif mode == "regression":
        classification_values = transform_regression_to_classification_torch(values)
        return calculate_classifier_weights_torch(classification_values.long())
    else:
        raise ValueError(
            f"Invalid mode: {mode}. Choose 'classification' or 'regression'."
        )


def get_label_balanced_sampler(
    labels: TensorDataset, mode: Literal["classification", "regression"]
) -> WeightedRandomSampler:
    """
    Generates a weighted random sampler for balanced labels, supporting multi-channel labels.

    Args:
        labels (TensorDataset): TensorDataset of labels (even for single channel).
        mode (Literal["classification", "regression"]): 'classification' or 'regression' mode.

    Returns:
        WeightedRandomSampler: A sampler that weights samples to balance labels.
    """
    if not isinstance(labels, TensorDataset):
        raise TypeError("Labels must be a TensorDataset.")

    channel_weights_list = [
        generate_sample_weights(channel_labels, mode=mode)
        for channel_labels in labels.tensors
    ]
    combined_weights = torch.stack(channel_weights_list).sum(dim=0)
    normalized_weights = combined_weights / combined_weights.sum()
    sampler = WeightedRandomSampler(
        weights=normalized_weights.cpu().numpy().flatten(),  # type: ignore
        num_samples=len(normalized_weights),
        replacement=True,
    )
    return sampler


def train(
    model: MolNet_Diastereomeric_resolutions,
    device,
    loader,
    optimizer,
    batch_size,
    num_points,
    is_regression: bool = False,
):
    y_true = []
    y_pred = []
    for step, batch in enumerate(tqdm(loader, desc="Iteration")):
        *components, solv, y = batch
        comps_permuted = []
        for comp in components:
            comp = comp.to(device).to(torch.float32)
            comp = comp.permute(0, 2, 1)
            comps_permuted.append(comp)
        solv = solv[0].to(device).to(torch.float32)
        y = torch.stack(y, dim=1).to(device).float()
        if y.shape[1] == 1:
            y = y.squeeze(1)
        idx_base = (
            torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
        )

        model.train()
        pred = model(*comps_permuted, solvent=solv, idx_base=idx_base)
        assert pred.shape == y.shape
        if is_regression:
            loss = F.mse_loss(pred, y)
        else:
            loss = F.binary_cross_entropy(pred, y)
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        y_true.append(y.detach().cpu())
        y_pred.append(pred.detach().cpu())

    y_true = torch.cat(y_true, dim=0)
    y_pred = torch.cat(y_pred, dim=0)
    return y_true, y_pred


def eval(model, device, loader, batch_size, num_points):
    model.eval()
    y_true = []
    y_pred = []
    for _, batch in enumerate(tqdm(loader, desc="Iteration")):
        *components, solv, y = batch
        comps_permuted = []
        for comp in components:
            comp = comp.to(device).to(torch.float32)
            comp = comp.permute(0, 2, 1)
            comps_permuted.append(comp)
        solv = solv[0].to(device).to(torch.float32)
        y = torch.stack(y, dim=1).to(device).float()
        if y.shape[1] == 1:
            y = y.squeeze(1)
        idx_base_len = comps_permuted[0].shape[0]
        idx_base = (
            torch.arange(0, idx_base_len, device=device).view(-1, 1, 1) * num_points
        )

        with torch.no_grad():
            pred = model(*comps_permuted, solvent=solv, idx_base=idx_base)

        y_true.append(y.detach().cpu())
        y_pred.append(pred.detach().cpu())

    y_true = torch.cat(y_true, dim=0)
    y_pred = torch.cat(y_pred, dim=0)
    return y_true, y_pred


def compute_metrics(
    y_true: torch.Tensor, y_pred: torch.Tensor, is_regression: bool
) -> dict:
    y_true_np = y_true.numpy()
    y_pred_np = y_pred.numpy()
    metrics = {}
    if is_regression:
        metrics["loss_mfrac"] = np.mean((y_pred_np[:, 0] - y_true_np[:, 0]) ** 2)
        metrics["loss_ee"] = np.mean((y_pred_np[:, 1] - y_true_np[:, 1]) ** 2)
        metrics["loss"] = (metrics["loss_mfrac"] + metrics["loss_ee"]) / 2
    else:
        metrics["auc"] = roc_auc_score(y_true_np, y_pred_np, multi_class="raise")
        metrics["acc"] = accuracy_score(y_true_np, y_pred_np > 0.5)
    return metrics


def check_improved(current: float, best: float, mode: str) -> bool:
    return current < best if mode == "regression" else current > best


def batch_filter(supp):
    for mol in supp:  # remove empty molecule
        if mol is None:
            continue
        if len(Chem.MolToMolBlock(mol).split("\n")) <= 6:
            continue
        yield mol


if __name__ == "__main__":
    # Training settings
    parser = argparse.ArgumentParser(description="3DMolCSP (train)")
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/molnet_train_s.yaml",
        help="Path to configuration",
    )
    parser.add_argument(
        "--log_dir", type=str, default="./logs/", help="tensorboard log directory"
    )
    parser.add_argument(
        "--resume_path", type=str, default="", help="Pretrained model path"
    )
    parser.add_argument(
        "--transfer", action="store_true", help="Whether to load the pretrained encoder"
    )

    parser.add_argument(
        "--device", type=int, default=0, help="which gpu to use if any (default: 0)"
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--no_cuda", type=bool, default=False, help="enables CUDA training"
    )

    args = parser.parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()

    set_seed(args.seed)

    # load the configuration file
    with open(args.config, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    device = (
        torch.device("cuda:" + str(args.device))
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    model = MolNet_Diastereomeric_resolutions(config["model_para"], args.device).to(
        device
    )
    is_regression = config["model_para"]["out_channels"] == 2
    print(
        f"Will train model in {'regression' if is_regression else 'classification'} mode"
    )
    num_params = sum(p.numel() for p in model.parameters())
    # print(f'{str(model)} #Params: {num_params}')
    print("#Params: {}".format(num_params))

    print("Loading the data...")
    df = pd.read_csv(config["paths"]["train_data"])
    with open(config["paths"]["index_file"], "rb") as f:
        smi2idx = pickle.load(f)
    reactant_indices = [
        smi2idx[canonicalize_smiles(smiles)] for smiles in df["reactant"]
    ]
    separator_indices = [
        smi2idx[canonicalize_smiles(smiles)] for smiles in df["separator"]
    ]
    all_mols = Chem.SDMolSupplier(config["paths"]["all_data"])

    reactant_supp = [all_mols[idx] for idx in reactant_indices]
    separator_supp = [all_mols[idx] for idx in separator_indices]
    assert all(
        [
            mol.GetIntProp("mol_index") == idx
            for mol, idx in zip(reactant_supp, reactant_indices)
        ]
    )
    assert all(
        [
            mol.GetIntProp("mol_index") == idx
            for mol, idx in zip(separator_supp, separator_indices)
        ]
    )

    reactant_set = DiastereomericResolutionDataset(
        reactant_supp, num_points=config["model_para"]["num_atoms"], flipping=False
    )
    reactant_set_ena = DiastereomericResolutionDataset(
        separator_supp, num_points=config["model_para"]["num_atoms"], flipping=True
    )
    separator_set = DiastereomericResolutionDataset(
        separator_supp, num_points=config["model_para"]["num_atoms"], flipping=False
    )
    solvent_set = TensorDataset(get_solvent_encoding(df))
    if is_regression:
        labels = TensorDataset(
            torch.tensor(df["mass_balance_solid"].values),
            torch.tensor(df["ee_in_solid"].values).abs(),
        )
    else:
        labels = TensorDataset(torch.tensor(df["success"].values))

    train_set = StackDataset(
        reactant_set, reactant_set_ena, separator_set, solvent_set, labels
    )

    train_size = int(config["train_para"]["train_ratio"] * len(train_set))
    val_size = len(train_set) - train_size
    train_dataset, val_dataset = random_split(train_set, [train_size, val_size])
    *_, train_labels = train_dataset.dataset.datasets
    train_sampler = get_label_balanced_sampler(
        train_labels, mode="regression" if is_regression else "classification"
    )
    train_loader = DataLoader(
        train_set,
        batch_size=config["train_para"]["batch_size"],
        num_workers=config["train_para"]["num_workers"],
        drop_last=True,
        sampler=train_sampler,
    )

    valid_loader = DataLoader(
        val_dataset,
        batch_size=config["train_para"]["batch_size"],
        num_workers=config["train_para"]["num_workers"],
        drop_last=False,
    )

    print(
        f"Loaded {len(train_set)} training samples and {len(val_dataset)} validation samples."
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["train_para"]["lr"],
        weight_decay=config["train_para"]["weight_decay"],
    )
    scheduler = MultiStepLR(
        optimizer,
        milestones=config["train_para"]["scheduler"]["milestones"],
        gamma=config["train_para"]["scheduler"]["gamma"],
    )
    if is_regression:
        best_valid_metric = float("inf")
    else:
        best_valid_metric = -float("inf")

    if config["train_para"]["transfer"]:
        print("Load the pretrained encoder...")
        transfer_from_path = config["paths"]["transfer_model"]
        transfer_from_path = transfer_from_path.replace(".pt", f"_seed_{args.seed}.pt")
        state_dict = torch.load(transfer_from_path, map_location=device)[
            "model_state_dict"
        ]
        encoder_dict = {}
        for name, param in state_dict.items():
            if name.startswith("encoder"):
                encoder_dict[name] = param
        incompatible_keys = model.load_state_dict(encoder_dict, strict=False)
        all_keys = set(model.state_dict().keys())
        loaded_keys = all_keys - set(incompatible_keys.missing_keys)
        print(f"Loaded keys: {loaded_keys}")

    if args.resume_path != "":
        print("Load the checkpoints...")
        checkpoint = torch.load(args.resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        best_valid_metric = checkpoint["best_valid_metric"]

    model.to(device)

    if config["paths"]["model_checkpoint"] != "":
        checkpoint_dir = pathlib.Path(config["paths"]["model_checkpoint"])
        checkpoint_dir = checkpoint_dir.parent / checkpoint_dir.name.replace(".pt", f"_seed_{args.seed}.pt")
        checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
    else:
        checkpoint_dir = ""

    if args.log_dir != "":
        writer = SummaryWriter(log_dir=args.log_dir)

    early_stop_step = 5
    early_stop_patience = 0
    for epoch in range(1, config["train_para"]["epochs"] + 1):
        print("\n=====Epoch {}".format(epoch))

        print("Training...")
        y_true_train, y_pred_train = train(
            model,
            device,
            train_loader,
            optimizer,
            config["train_para"]["batch_size"],
            config["model_para"]["num_atoms"],
            is_regression,
        )
        train_metrics = compute_metrics(y_true_train, y_pred_train, is_regression)
        if is_regression:
            print(
                "Train Loss (mfrac): {:.4f} | Train Loss (ee): {:.4f} | Avg Train Loss: {:.4f}".format(
                    train_metrics["loss_mfrac"],
                    train_metrics["loss_ee"],
                    train_metrics["loss"],
                )
            )
        else:
            print(
                "Train ACC: {} | Train AUC: {}".format(
                    train_metrics["acc"], train_metrics["auc"]
                )
            )

        print("Evaluating...")
        y_true_val, y_pred_val = eval(
            model,
            device,
            valid_loader,
            config["train_para"]["batch_size"],
            config["model_para"]["num_atoms"],
        )

        valid_metrics = compute_metrics(y_true_val, y_pred_val, is_regression)
        if is_regression:
            print(
                "Valid Loss (mfrac): {:.4f} | Valid Loss (ee): {:.4f} | Avg Valid Loss: {:.4f}".format(
                    valid_metrics["loss_mfrac"],
                    valid_metrics["loss_ee"],
                    valid_metrics["loss"],
                )
            )
        else:
            print(
                "Valid ACC: {} | Valid AUC: {}".format(
                    valid_metrics["acc"], valid_metrics["auc"]
                )
            )

        if args.log_dir != "":
            if is_regression:
                writer.add_scalar("train/loss", train_metrics["loss"], epoch)
                writer.add_scalar("valid/loss", valid_metrics["loss"], epoch)
            else:
                writer.add_scalar("train/auc", train_metrics["auc"], epoch)
                writer.add_scalar("valid/auc", valid_metrics["auc"], epoch)

        current_valid_metric = (
            valid_metrics["loss"] if is_regression else valid_metrics["auc"]
        )
        mode = "regression" if is_regression else "classification"
        if check_improved(current_valid_metric, best_valid_metric, mode):
            best_valid_metric = current_valid_metric
            if checkpoint_dir != "":
                print("Saving checkpoint...")
                checkpoint = {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_valid_metric": best_valid_metric,
                    "num_params": num_params,
                }
                torch.save(checkpoint, checkpoint_dir.as_posix())
            early_stop_patience = 0
            print("Early stop patience reset")
        else:
            early_stop_patience += 1
            print(
                "Early stop count: {}/{}".format(early_stop_patience, early_stop_step)
            )

        scheduler.step()
        if is_regression:
            print("Best Avg Valid Loss so far: {:.4f}".format(best_valid_metric))
        else:
            print("Best AUC so far: {}".format(best_valid_metric))

        if early_stop_patience == early_stop_step:
            print("Early stop!")
            break

    if args.log_dir != "":
        writer.close()
