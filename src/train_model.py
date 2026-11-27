
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# Project paths
DATA_DIR = Path(r"C:\FakeVideoDetection\data\split_dataset")
MODEL_DIR = Path(r"C:\FakeVideoDetection\models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Use CPU
device = torch.device("cpu")
print("Using device:", device)

# Convert images to the size expected by the CNN
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

# Load train, validation and test images
train_data = datasets.ImageFolder(DATA_DIR / "train", transform=transform)
val_data = datasets.ImageFolder(DATA_DIR / "val", transform=transform)
test_data = datasets.ImageFolder(DATA_DIR / "test", transform=transform)

print("Classes:", train_data.classes)
print("Training images:", len(train_data))
print("Validation images:", len(val_data))
print("Test images:", len(test_data))

train_loader = DataLoader(train_data, batch_size=8, shuffle=True)
val_loader = DataLoader(val_data, batch_size=8, shuffle=False)
test_loader = DataLoader(test_data, batch_size=8, shuffle=False)

# Simple CNN model
class FakeVideoCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, 2)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

model = FakeVideoCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Train for a small number of epochs first
for epoch in range(5):
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Check validation accuracy
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images.to(device))
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels.to(device)).sum().item()
            total += labels.size(0)

    val_accuracy = 100 * correct / total if total else 0
    print(
        f"Epoch {epoch + 1}/5 | "
        f"Loss: {total_loss / max(1, len(train_loader)):.4f} | "
        f"Validation accuracy: {val_accuracy:.2f}%"
    )

# Save model and class names
torch.save({
    "model_state_dict": model.state_dict(),
    "classes": train_data.classes,
}, MODEL_DIR / "fake_video_cnn.pth")

print("Model saved to:", MODEL_DIR / "fake_video_cnn.pth")
