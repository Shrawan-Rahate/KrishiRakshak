"""Offline frozen-backbone transfer learning using local, licensed assets."""
import hashlib
import json
import random
import re
from pathlib import Path
from importlib.metadata import version

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from torchvision.transforms import RandomHorizontalFlip

from backend.vision.download import REV, TREES
from backend.vision.inference import CLASSES, LOCAL, MARGIN, THRESHOLD, decode, preprocess

SEED = 42


def split(rows):
    authors = json.loads((LOCAL / "leaf-map.json").read_text())
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    groups, hashes, exact = {}, [], {}
    missing = 0
    for i, (folder, name) in enumerate(rows):
        raw = (LOCAL / "images" / folder / name).read_bytes()
        img = decode(raw)
        stem = Path(name).stem.split("___", 1)[-1].lower()
        leaf_ids = [key for key in authors.get(stem, []) if key.startswith(folder + ":::")]
        missing += not bool(leaf_ids)
        # Some greenhouse filenames identify repeated shots with a numeric suffix.
        match = re.fullmatch(r"(gh_[a-z0-9._ ]*leaf [0-9]+)(?:\.[0-9]+)?", stem)
        if match:
            leaf_ids.append(folder + "::filename::" + match.group(1))
        checksum = hashlib.sha256(raw).hexdigest()
        if checksum in exact:
            parents[root(i)] = root(exact[checksum])
        exact[checksum] = i
        pixels = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        dhash = int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes())
        for j, previous in enumerate(hashes):
            if (dhash ^ previous).bit_count() <= 5:
                parents[root(i)] = root(j)
        hashes.append(dhash)
        for key in leaf_ids:
            if key in groups:
                parents[root(i)] = root(groups[key])
            groups[key] = i
    y = np.array([list(TREES).index(folder) for folder, _ in rows])
    group = np.array([root(i) for i in range(len(rows))])
    parts = [test for _, test in StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
             .split(y, y, group)]
    partitions = [np.concatenate(parts[2:]), parts[1], parts[0]]
    for i, left in enumerate(partitions):
        if len(set(y[left])) != 3:
            raise ValueError("Missing class in partition")
        for right in partitions[i + 1:]:
            if set(group[left]) & set(group[right]):
                raise ValueError("Leaf group overlap")
    return partitions, y, missing, group


def train():
    import timm

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    rows = json.loads((LOCAL / "subset.json").read_text())
    files = {(path.parent.name, path.name) for path in (LOCAL / "images").glob("*/*") if path.is_file() and not path.name.startswith(".")}
    if len(rows) != 450 or set(map(tuple, rows)) != files or len(files) != 450:
        raise ValueError("Image inventory differs from the 450-image manifest")
    (train_idx, val_idx, test_idx), labels, missing, groups = split(rows)
    if np.bincount(labels).tolist() != [150, 150, 150]:
        raise ValueError("Expected 150 images per class")
    if sorted(np.concatenate((train_idx, val_idx, test_idx))) != list(range(len(rows))):
        raise ValueError("Partitions must cover every image exactly once")
    for name, idx in zip(("train", "validation", "test"), (train_idx, val_idx, test_idx)):
        print(name, "class counts", np.bincount(labels[idx]).tolist(), "groups", len(set(groups[idx])), flush=True)
    model = timm.create_model("mobilenetv3_small_100.lamb_in1k", pretrained=False)
    weights = LOCAL / "pretrained.safetensors"
    model.load_state_dict(load_file(weights))
    model.reset_classifier(3)
    model.requires_grad_(False)
    model.get_classifier().requires_grad_(True)
    model.eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    def features(indices, augment=False):
        batches = []
        transform = preprocess()
        flip = RandomHorizontalFlip()
        for start in range(0, len(indices), 16):
            batch = []
            for i in indices[start:start + 16]:
                folder, name = rows[i]
                image = decode((LOCAL / "images" / folder / name).read_bytes())
                batch.append(transform(flip(image) if augment else image))
            with torch.no_grad():
                x = model.forward_features(torch.stack(batch).to(device))
                batches.append(model.forward_head(x, pre_logits=True).cpu())
        return torch.cat(batches)

    try:
        model.to(device)
        fit = torch.cat([features(train_idx), features(train_idx, True)])
        val = features(val_idx)
    except RuntimeError:
        if device != "mps":
            raise
        device = "cpu"
        model.cpu()
        fit = torch.cat([features(train_idx), features(train_idx, True)])
        val = features(val_idx)

    print("Training device", device, flush=True)
    fit, val = fit.to(device), val.to(device)
    head = model.get_classifier()
    opt = torch.optim.AdamW(head.parameters(), lr=.003)
    loss = torch.nn.CrossEntropyLoss()
    y_train = torch.tensor(labels[train_idx].tolist() * 2, device=device)
    y_val = torch.tensor(labels[val_idx], device=device)
    best, stale, best_epoch = float("inf"), 0, 0
    for epoch in range(1, 26):
        for indices in torch.randperm(len(fit)).split(32):
            opt.zero_grad()
            loss(head(fit[indices]), y_train[indices]).backward()
            opt.step()
        with torch.no_grad():
            score = loss(head(val), y_val).item()
        print(f"Epoch {epoch:02d} validation_loss={score:.6f}", flush=True)
        if score < best - 1e-4:
            best, stale, best_epoch = score, 0, epoch
            state = {key: value.detach().clone() for key, value in head.state_dict().items()}
        else:
            stale += 1
            if stale == 4:
                break
    head.load_state_dict(state)
    model.to(device)
    test = features(test_idx)
    with torch.no_grad():
        probabilities = model.cpu().get_classifier()(test).softmax(1)
        leaders, indices = probabilities.topk(2, dim=1)
        pred = indices[:, 0].numpy()
        accepted = ((leaders[:, 0] >= THRESHOLD) & (leaders[:, 0] - leaders[:, 1] >= MARGIN)).numpy()
    target = labels[test_idx]
    report = {"source_revision": REV, "seed": SEED, "device": device, "best_epoch": best_epoch,
              "epochs_run": epoch, "class_order": CLASSES, "missing_author_group": missing,
              "versions": {key: version(key) for key in ("torch", "torchvision", "Pillow", "timm", "scikit-learn")},
              "accepted": int(accepted.sum()), "test_rows": len(accepted),
              "accepted_accuracy": accuracy_score(target[accepted], pred[accepted]) if accepted.any() else None,
              "preprocessing": "EXIF transpose, RGB, bicubic short-side 256, center crop 224, ImageNet normalization",
              "training": "frozen eval-mode backbone, AdamW .003, batch 32, max 25 epochs, patience 4",
              "split": "five stratified group folds, 3 train / 1 validation / 1 test",
              "leaf_map_sha256": hashlib.sha256((LOCAL / "leaf-map.json").read_bytes()).hexdigest(),
              "pretrained_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
              "partitions": {name: [{"file": rows[i], "group": int(groups[i])} for i in part]
                             for name, part in zip(("train", "validation", "test"),
                                                   (train_idx, val_idx, test_idx))},
              "accuracy": accuracy_score(target, pred),
              "metrics": classification_report(target, pred, labels=[0, 1, 2],
                                               target_names=CLASSES, output_dict=True, zero_division=0),
              "confusion_matrix": confusion_matrix(target, pred, labels=[0, 1, 2]).tolist()}
    temporary = LOCAL / "tomato.partial"
    save_file(model.state_dict(), temporary, metadata={"format": "1", "classes": json.dumps(CLASSES)})
    temporary.replace(LOCAL / "tomato.safetensors")
    (LOCAL / "evaluation.json").write_text(json.dumps(report, indent=2))
    print({key: report[key] for key in ("accuracy", "best_epoch", "device", "confusion_matrix")})


if __name__ == "__main__":
    train()
