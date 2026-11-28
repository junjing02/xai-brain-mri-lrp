"""Brain MRI tumour classifier (VGG16) and Layer-wise Relevance Propagation.

Adapted from deepfindr/xai-series 05_lrp.py (commit 9154241) for WQF7009 Assignment 2.

Two ways to use this file:
1. Train (run once, from the xai-series folder):
       python 05_lrp.py                  # defaults follow the starter: 10 epochs, batch 32, lr 1e-5
       python 05_lrp.py --help           # list all options
   This saves checkpoints/brain_vgg16.pth and CSV records in outputs/.
2. Import in the notebook (no training happens on import):
       import importlib; lrp = importlib.import_module("05_lrp")
       model, ckpt = lrp.load_checkpoint("checkpoints/brain_vgg16.pth", device)
       relevance, logits, target = lrp.apply_lrp_on_vgg16(model, image, target=None)
"""
import argparse
import copy
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms

# %% Paths and fixed settings
PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN_ROOT = PROJECT_ROOT / "data" / "brain_mri" / "training"
TEST_ROOT = PROJECT_ROOT / "data" / "brain_mri" / "testing"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
IMG_SIZE = 255  # same as the starter script


def get_device():
    """Use an NVIDIA GPU if present, else the Apple GPU (MPS), else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    """Fix the random seeds (Python, NumPy, PyTorch) so that runs repeat."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# %% Data
def make_transform():
    """Starter preprocessing: resize to 255x255 and scale pixels to [0, 1].
    No ImageNet normalisation, so the LRP input bounds stay [0, 1]."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])


def load_datasets():
    """Load training and testing folders and check that the class mappings agree."""
    train_dataset = torchvision.datasets.ImageFolder(root=TRAIN_ROOT, transform=make_transform())
    test_dataset = torchvision.datasets.ImageFolder(root=TEST_ROOT, transform=make_transform())
    if train_dataset.class_to_idx != test_dataset.class_to_idx:
        raise ValueError(f"Class mappings differ: {train_dataset.class_to_idx} vs {test_dataset.class_to_idx}")
    return train_dataset, test_dataset


def file_md5(path):
    """MD5 hash of the file bytes; equal hashes = identical image files."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def make_val_split(train_dataset, val_frac, seed):
    """Split a validation set from the training images only.

    Stratified by class, and grouped by MD5 hash: exact duplicate files always go to
    the same side, so no image is in both the training and validation subsets."""
    rng = random.Random(seed)
    groups = {}  # (class index, md5) -> list of sample indices
    for idx, (path, label) in enumerate(train_dataset.samples):
        groups.setdefault((label, file_md5(path)), []).append(idx)
    train_idx, val_idx = [], []
    for label in sorted(set(train_dataset.targets)):
        class_groups = [g for (lab, _), g in groups.items() if lab == label]
        rng.shuffle(class_groups)
        n_class = sum(len(g) for g in class_groups)
        n_val_target = round(val_frac * n_class)
        n_val = 0
        for g in class_groups:
            if n_val < n_val_target:
                val_idx += g
                n_val += len(g)
            else:
                train_idx += g
    return sorted(train_idx), sorted(val_idx)


def find_test_duplicates_of_train(train_dataset, test_dataset):
    """Return test sample indices whose file is byte-identical to a training file."""
    train_hashes = {file_md5(p) for p, _ in train_dataset.samples}
    return [i for i, (p, _) in enumerate(test_dataset.samples) if file_md5(p) in train_hashes]


def class_counts(dataset, indices=None):
    """Number of images per class, for the whole dataset or for the given indices."""
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}
    targets = dataset.targets if indices is None else [dataset.targets[i] for i in indices]
    return {idx_to_class[c]: targets.count(c) for c in sorted(idx_to_class)}


# %% Model
class CNNModel(nn.Module):
    """VGG16 with the final layer replaced by 4 outputs (one per class)."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vgg16 = models.vgg16(weights=weights)
        in_feats = self.vgg16.classifier[6].in_features
        self.vgg16.classifier[6] = nn.Linear(in_feats, 4)

    def forward(self, x):
        return self.vgg16(x)


def save_checkpoint(path, model, class_to_idx, extra):
    """Save the weights with the class mapping and the run settings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "class_to_idx": class_to_idx,
        "img_size": IMG_SIZE,
        "arch": "vgg16, classifier[6] -> Linear(4096, 4)",
        **extra,
    }, path)


def load_checkpoint(path, device):
    """Rebuild the model, load the trained weights and switch to evaluation mode."""
    # Checkpoints saved before the str() fix in main() store torch.__version__ as a TorchVersion object;
    # allow only that class so weights_only=True (safe loading) still works for them.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ckpt = torch.load(path, map_location=device, weights_only=True)
    model = CNNModel(pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt


# %% Training and validation
@torch.no_grad()
def evaluate(model, loader, device, loss_fn):
    """Mean loss and accuracy over all images in the loader (no training)."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        total_loss += loss_fn(outputs, labels).item() * len(labels)
        correct += (outputs.argmax(1) == labels).sum().item()
        n += len(labels)
    return total_loss / n, correct / n


def train(model, train_loader, val_loader, device, epochs, lr, ckpt_path, class_to_idx, ckpt_extra):
    """Train all layers with Adam and cross-entropy (as in the starter).
    Model selection: keep the epoch with the highest validation accuracy
    (lower validation loss breaks ties). The test set is not used here."""
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        total_loss, correct, n = 0.0, 0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()  # one Adam step per batch
            outputs = model(inputs)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            n += len(labels)
        val_loss, val_acc = evaluate(model, val_loader, device, loss_fn)
        row = {"epoch": epoch, "train_loss": total_loss / n, "train_acc": correct / n,
               "val_loss": val_loss, "val_acc": val_acc, "seconds": round(time.time() - start, 1)}
        # Save only when this epoch is the best so far, so the file always holds the best epoch
        improved = best is None or (val_acc, -val_loss) > (best["val_acc"], -best["val_loss"])
        if improved:
            best = row
            save_checkpoint(ckpt_path, model, class_to_idx, {**ckpt_extra, "epoch": epoch,
                                                              "val_acc": val_acc, "val_loss": val_loss})
        row["saved"] = improved
        history.append(row)
        print(f"epoch {epoch:2d}  train_loss {row['train_loss']:.4f}  train_acc {row['train_acc']:.4f}  "
              f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  {row['seconds']}s" + ("  [saved]" if improved else ""))
    return history, best


# %% Layer-wise relevance propagation for VGG16
# Based on the starter code, which follows the LRP tutorial by Montavon et al.:
# https://git.tu-berlin.de/gmontavon/lrp-tutorial
# Montavon et al. (2019) Layer-Wise Relevance Propagation: An Overview. In: Explainable AI, LNCS 11700.

def new_layer(layer, g):
    """Clone a layer and pass its parameters through the function g."""
    layer = copy.deepcopy(layer)
    try: layer.weight = torch.nn.Parameter(g(layer.weight))
    except AttributeError: pass
    try: layer.bias = torch.nn.Parameter(g(layer.bias))
    except AttributeError: pass
    return layer


def no_bias_layer(layer, g):
    """Clone a layer, pass its weights through g and set its bias to zero (used by the z^B rule)."""
    layer = new_layer(layer, g)
    layer.bias = torch.nn.Parameter(torch.zeros_like(layer.bias))
    return layer


def dense_to_conv(layers):
    """Rewrite the dense (Linear) layers as convolutions, so that LRP can treat all layers the same way.
    The first dense layer becomes a 7x7 convolution over the 512 x 7 x 7 feature maps; the others become 1x1."""
    newlayers = []
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            if i == 0:
                m, n = 512, layer.weight.shape[0]
                newlayer = nn.Conv2d(m, n, 7)
                newlayer.weight = nn.Parameter(layer.weight.reshape(n, m, 7, 7))
            else:
                m, n = layer.weight.shape[1], layer.weight.shape[0]
                newlayer = nn.Conv2d(m, n, 1)
                newlayer.weight = nn.Parameter(layer.weight.reshape(n, m, 1, 1))
            newlayer.bias = nn.Parameter(layer.bias)
            newlayers += [newlayer]
        else:
            newlayers += [layer]
    return newlayers


def get_linear_layer_indices(model):
    """Positions of the dense layers in the full layer list (features + avgpool + classifier)."""
    offset = len(model.vgg16._modules['features']) + 1
    indices = []
    for i, layer in enumerate(model.vgg16._modules['classifier']):
        if isinstance(layer, nn.Linear):
            indices.append(i)
    return [offset + val for val in indices]


# Rules per layer index (VGG16: 0-30 features, 31 avgpool, 32-38 classifier):
#   layer 0           z^B rule with pixel bounds [0, 1]           ("Step 5" in the starter)
#   layers 1-16       LRP-gamma, gamma = 0.25
#   layers 17-30      LRP-epsilon, epsilon = 0.25 * RMS(z), the root mean square of z in that layer
#   layers >= 31      LRP-0
# Max pooling is treated as average pooling in the backward pass (as in the starter).
# Short label saved in run_config.json and summary.json ("std" in it means the RMS above).
LRP_RULES = "layer 0: z^B [0,1]; 1-16: gamma 0.25; 17-30: epsilon 0.25*std; >=31: LRP-0; maxpool as avgpool"


def apply_lrp_on_vgg16(model, image, target=None, first_layer_rule="zb"):
    """Explain one image.

    image:  tensor (3, H, W) with values in [0, 1].
    target: class index to explain; None explains the predicted class.
    first_layer_rule: "zb" (default) or "gamma" (the starter behaviour).
    Returns (relevance of shape (1, 3, H, W), logits of shape (4,), target index)."""
    model.eval()  # dropout off, so the explanation matches the prediction
    device = image.device
    image = torch.unsqueeze(image, 0)
    with torch.enable_grad():
        # >>> Step 1: Extract layers
        layers = list(model.vgg16._modules['features']) \
            + [model.vgg16._modules['avgpool']] \
            + dense_to_conv(list(model.vgg16._modules['classifier']))
        linear_layer_indices = get_linear_layer_indices(model)

        # >>> Step 2: Propagate image through layers and store activations
        n_layers = len(layers)
        activations = [image] + [None] * n_layers
        for layer in range(n_layers):
            # Layer 32 (first dense layer, now a 7x7 conv) needs the flat vector back in 512 x 7 x 7 shape
            if layer in linear_layer_indices and layer == 32:
                activations[layer] = activations[layer].reshape((1, 512, 7, 7))
            activation = layers[layer].forward(activations[layer])
            if isinstance(layers[layer], torch.nn.modules.pooling.AdaptiveAvgPool2d):
                activation = torch.flatten(activation, start_dim=1)
            activations[layer + 1] = activation

        # >>> Step 3: Keep only the target class score at the output
        logits = activations[-1].detach().reshape(-1)
        if target is None:
            target = int(logits.argmax())
        # All other class scores are set to 0, so only the target class is explained
        mask = torch.zeros_like(activations[-1])
        mask.view(-1)[target] = 1.0
        activations[-1] = (activations[-1] * mask).detach()

        # >>> Step 4: Backpropagate relevance scores
        relevances = [None] * n_layers + [activations[-1]]
        for layer in range(0, n_layers)[::-1]:
            current = layers[layer]
            # Max pooling is replaced by average pooling in the backward pass (as in the starter)
            if isinstance(current, torch.nn.MaxPool2d):
                layers[layer] = torch.nn.AvgPool2d(2)
                current = layers[layer]
            if layer == 0 and first_layer_rule == "zb":
                # >>> Step 5: z^B rule for the pixel layer, input bounds l = 0 and h = 1
                # The bias terms cancel in z^B (b - b+ - b- = 0), so they are left out here.
                # With them, float rounding made z exactly 0 at some border pixels (0/0 = NaN).
                a = activations[0].detach().requires_grad_(True)
                lb = torch.zeros_like(a).requires_grad_(True)
                hb = torch.ones_like(a).requires_grad_(True)
                z = no_bias_layer(current, lambda p: p).forward(a) \
                    - no_bias_layer(current, lambda p: p.clamp(min=0)).forward(lb) \
                    - no_bias_layer(current, lambda p: p.clamp(max=0)).forward(hb)
                z = z + 1e-9
                s = torch.where(z > 0, relevances[1] / z, torch.zeros_like(z)).detach()
                (z * s).sum().backward()
                relevances[0] = (a * a.grad + lb * lb.grad + hb * hb.grad).detach()
            elif isinstance(current, (torch.nn.Conv2d, torch.nn.AvgPool2d, torch.nn.Linear)):
                # Standard LRP step: z = forward pass with modified weights (rho), s = R / z, c = gradient, R = a * c
                activations[layer] = activations[layer].detach().requires_grad_(True)
                if layer <= 16:       rho = lambda p: p + 0.25 * p.clamp(min=0); incr = lambda z: z + 1e-9
                if 17 <= layer <= 30: rho = lambda p: p;                         incr = lambda z: z + 1e-9 + 0.25 * ((z ** 2).mean() ** .5).detach()
                if layer >= 31:       rho = lambda p: p;                         incr = lambda z: z + 1e-9
                z = incr(new_layer(current, rho).forward(activations[layer]))
                # Safe division: the epsilon stabiliser is added without sign, so a negative z can become
                # exactly 0 (0/0 = NaN, seen on MPS at layer 17). Those positions pass on no relevance.
                s = torch.where(z != 0, relevances[layer + 1] / z, torch.zeros_like(z)).detach()
                (z * s).sum().backward()
                c = activations[layer].grad
                relevances[layer] = (activations[layer] * c).detach()
            else:
                # ReLU, dropout (off in eval mode) and the adaptive avgpool pass relevance on unchanged.
                # The avgpool is an identity here: a 255 x 255 input already gives 7 x 7 feature maps.
                relevances[layer] = relevances[layer + 1]
    return relevances[0], logits.cpu(), target


def relevance_to_heatmap(relevance):
    """Sum the 3 colour channels and divide by the largest absolute value.
    Result is in [-1, 1] and zero stays zero, so plot it with cmap="seismic", vmin=-1, vmax=1
    (red = evidence for the target class, blue = evidence against)."""
    r = relevance[0].sum(dim=0).cpu().numpy()
    m = np.abs(r).max()
    return r / m if m > 0 else r


# %% Command-line training run
def write_csv(path, rows, fieldnames):
    """Write a list of dicts to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    """Train once, save the best checkpoint and the records in outputs/, then run one LRP test."""
    parser = argparse.ArgumentParser(description="Train the VGG16 brain MRI classifier and save a checkpoint.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "brain_vgg16.pth")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, device {device}")

    # Data and checks
    train_full, test_dataset = load_datasets()
    print("TRAIN_ROOT:", TRAIN_ROOT)
    print("TEST_ROOT: ", TEST_ROOT)
    print("class_to_idx (training = testing):", train_full.class_to_idx)
    print("training counts:", class_counts(train_full), "total", len(train_full))
    print("testing counts: ", class_counts(test_dataset), "total", len(test_dataset))

    # Validation images come from the training folder only; the test folder is never used for training
    train_idx, val_idx = make_val_split(train_full, args.val_frac, args.seed)
    print("train subset:", class_counts(train_full, train_idx), "total", len(train_idx))
    print("val subset:  ", class_counts(train_full, val_idx), "total", len(val_idx))

    dup_test = find_test_duplicates_of_train(train_full, test_dataset)
    print(f"test images that are exact copies of a training image: {len(dup_test)} of {len(test_dataset)}")

    idx_to_class = {v: k for k, v in train_full.class_to_idx.items()}
    subset_of = {i: "train" for i in train_idx} | {i: "val" for i in val_idx}
    write_csv(OUTPUT_DIR / "split.csv",
              [{"path": str(Path(p).relative_to(PROJECT_ROOT)), "class": idx_to_class[y], "subset": subset_of[i]}
               for i, (p, y) in enumerate(train_full.samples)],
              ["path", "class", "subset"])
    write_csv(OUTPUT_DIR / "test_duplicates_of_train.csv",
              [{"test_index": i, "path": str(Path(test_dataset.samples[i][0]).relative_to(PROJECT_ROOT)),
                "class": idx_to_class[test_dataset.samples[i][1]]} for i in dup_test],
              ["test_index", "path", "class"])

    # Loaders (fixed generator so the shuffle order repeats for the same seed)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train_full, train_idx),
                                               batch_size=args.batch_size, shuffle=True, generator=g,
                                               num_workers=args.num_workers)
    val_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train_full, val_idx),
                                             batch_size=args.batch_size, shuffle=False,
                                             num_workers=args.num_workers)

    # Model and training
    model = CNNModel(pretrained=True).to(device)
    ckpt_extra = {"seed": args.seed, "lr": args.lr, "batch_size": args.batch_size, "epochs_run": args.epochs,
                  "val_frac": args.val_frac, "torch_version": str(torch.__version__), "device": str(device)}
    history, best = train(model, train_loader, val_loader, device, args.epochs, args.lr,
                          args.checkpoint, train_full.class_to_idx, ckpt_extra)
    write_csv(OUTPUT_DIR / "train_history.csv", history, list(history[0].keys()))
    with open(OUTPUT_DIR / "run_config.json", "w") as f:
        json.dump({**ckpt_extra, "checkpoint": str(args.checkpoint), "best_epoch": best["epoch"],
                   "best_val_acc": best["val_acc"], "best_val_loss": best["val_loss"],
                   "lrp_rules": LRP_RULES}, f, indent=2)
    print(f"best epoch {best['epoch']}: val_acc {best['val_acc']:.4f}, val_loss {best['val_loss']:.4f}")
    print("checkpoint saved to", args.checkpoint)

    # Smoke test: LRP on the first test image with the saved checkpoint.
    # The full test evaluation is done in the notebook, not here.
    model, _ = load_checkpoint(args.checkpoint, device)
    image, label = test_dataset[0]
    relevance, logits, target = apply_lrp_on_vgg16(model, image.to(device))
    print(f"LRP smoke test on {Path(test_dataset.samples[0][0]).name}: label {idx_to_class[label]}, "
          f"target {idx_to_class[target]}, logit {logits[target]:.3f}, "
          f"sum of input relevance {relevance.sum().item():.3f}, relevance shape {tuple(relevance.shape)}")


if __name__ == "__main__":
    main()
