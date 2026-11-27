
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models
from torchvision.models import EfficientNet_B0_Weights

DATA_DIR = Path(r"C:\FakeVideoDetection\data\split_dataset")
MODEL_PATH = Path(
    r"C:\FakeVideoDetection\models\efficientnet_fake_video.pth"
)

device = torch.device("cpu")
checkpoint = torch.load(
    MODEL_PATH, map_location=device, weights_only=True
)

classes = checkpoint["classes"]
weights = EfficientNet_B0_Weights.DEFAULT

test_data = datasets.ImageFolder(
    DATA_DIR / "test",
    transform=weights.transforms()
)
test_loader = DataLoader(
    test_data, batch_size=4, shuffle=False
)

model = models.efficientnet_b0(weights=None)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

print("Checkpoint:", MODEL_PATH.name)
print("Model classes:", classes)
print("Test dataset classes:", test_data.class_to_idx)
print("Test images:", len(test_data))

correct = 0
total = 0
class_correct = [0] * len(classes)
class_total = [0] * len(classes)
confusion = torch.zeros(len(classes), len(classes), dtype=torch.int64)

with torch.inference_mode():
    for images, labels in test_loader:
        outputs = model(images.to(device))
        predictions = outputs.argmax(dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

        for actual, predicted in zip(labels, predictions):
            a = actual.item()
            p = predicted.item()
            class_total[a] += 1
            confusion[a, p] += 1
            if a == p:
                class_correct[a] += 1

print("\nEFFICIENTNET TEST RESULTS")
print("-------------------------")
print(f"Accuracy: {100 * correct / total:.2f}%" if total else "No test images")

for i, name in enumerate(classes):
    n = class_total[i]
    c = class_correct[i]
    acc = 100 * c / n if n else 0
    print(f"{name}: {c}/{n} correct ({acc:.2f}%)")

print("\nConfusion matrix (rows=actual, columns=predicted)")
print("Class order:", classes)
print(confusion)
