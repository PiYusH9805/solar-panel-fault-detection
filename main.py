"""Solar image pipeline with a separate, offline smoke test."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def samples(root):
    for split, size in (("train", 8), ("val", 3), ("test", 3)):
        for label in ("clear", "marked"):
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(size):
                image = Image.new("RGB", (96, 96), (24 + i, 50, 100))
                draw = ImageDraw.Draw(image)
                for x in range(0, 96, 16):
                    draw.line((x, 0, x, 95), fill="gray")
                if label == "marked":
                    draw.line((10, 10 + i, 75, 85 - i), fill="white", width=5)
                image.save(folder / f"{i}.png")


def transform(training=False):
    steps = [transforms.Resize((224, 224))]
    if training:
        steps.append(transforms.RandomHorizontalFlip())
    return transforms.Compose(steps + [transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])])


def network(classes, pretrained=False):
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.features.requires_grad_(False)
    model.classifier[1] = nn.Linear(model.last_channel, classes)
    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    truth, guesses = [], []
    for images, labels in loader:
        truth.extend(labels.tolist())
        guesses.extend(model(images.to(device)).argmax(1).tolist())
    names = loader.dataset.classes
    ids = list(range(len(names)))
    report = classification_report(truth, guesses, labels=ids, target_names=names,
                                   output_dict=True, zero_division=0)
    report["labels"] = names
    report["confusion_matrix"] = confusion_matrix(truth, guesses, labels=ids).tolist()
    return report


def train(root, out, epochs, demo):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = [datasets.ImageFolder(root / part, transform(part == "train"))
            for part in ("train", "val", "test")]
    names = sets[0].classes
    if len(names) < 2 or any(s.classes != names for s in sets):
        raise ValueError("Use the same two or more class folders in every split.")
    training, validation, testing = [
        DataLoader(s, batch_size=8, shuffle=i == 0) for i, s in enumerate(sets)]
    model = network(len(names), pretrained=not demo).to(device)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001)
    out.mkdir(exist_ok=True, parents=True)
    best = -1
    for epoch in range(epochs):
        model.eval()  # keep frozen batch normalization statistics
        model.classifier.train()
        for images, labels in training:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        score = evaluate(model, validation, device)["macro avg"]["f1-score"]
        print("Epoch", epoch + 1, "validation macro F1", score)
        if score > best:
            best = score
            torch.save(dict(classes=names, state=model.state_dict(), demo=demo), out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True)["state"])
    results = evaluate(model, testing, device)
    results.update(synthetic=demo, best_validation_f1=best)
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(out / "metrics.json")


def predict(path, out):
    saved = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model = network(len(saved["classes"]))
    model.load_state_dict(saved["state"])
    model.eval()
    with Image.open(path) as image, torch.no_grad():
        scores = model(transform()(image.convert("RGB")).unsqueeze(0))
    return saved["classes"][scores.argmax().item()]


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--data", type=Path)
    group.add_argument("--predict", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    out = Path("outputs/model")
    if args.predict:
        print(predict(args.predict, out))
    elif args.data:
        train(args.data, out, args.epochs, False)
    else:
        print("Synthetic smoke test with random weights. No real fault predictions.")
        folder = Path("outputs/demo")
        samples(folder / "images")
        train(folder / "images", folder, 1, True)
        print(predict(folder / "images/test/clear/0.png", folder))