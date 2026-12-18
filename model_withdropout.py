import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import TensorDataset, DataLoader, random_split
import matplotlib.pyplot as plt

# ---------------------------------
# 1. Device and Dataset
# ---------------------------------

torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

transform = transforms.ToTensor()

train_data = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# ---------------------------------
# 2. Prepare Known Training Data
# ---------------------------------

known_mask = train_data.targets < 5

X_train = train_data.data[known_mask].unsqueeze(1).float() / 255.0
y_train = train_data.targets[known_mask].long()

full_dataset = TensorDataset(X_train, y_train)

# Keep 20% data for validation
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

train_dataset, val_dataset = random_split(
    full_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=256,
    shuffle=False
)

# ---------------------------------
# 3. Prepare Test Data
# ---------------------------------

known_test_mask = test_data.targets < 5
unknown_test_mask = test_data.targets >= 5

X_test_known = (
    test_data.data[known_test_mask].unsqueeze(1).float() / 255.0
)
y_test_known = test_data.targets[known_test_mask].long()

X_test_unknown = (
    test_data.data[unknown_test_mask].unsqueeze(1).float() / 255.0
)
y_test_unknown = test_data.targets[unknown_test_mask].long()

known_test_loader = DataLoader(
    TensorDataset(X_test_known, y_test_known),
    batch_size=256,
    shuffle=False
)

unknown_test_loader = DataLoader(
    TensorDataset(X_test_unknown, y_test_unknown),
    batch_size=256,
    shuffle=False
)

print("Known test images:", len(y_test_known))
print("Unknown test images:", len(y_test_unknown))

# ---------------------------------
# 4. Build MC Dropout Network
# ---------------------------------

class MCDropoutClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.3)
        self.layer2 = nn.Linear(128, 5)

    def forward(self, x):

        x = self.flatten(x)
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)

        return x


model = MCDropoutClassifier().to(device)

print(model)

# ---------------------------------
# 5. Loss and Optimizer
# ---------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# ---------------------------------
# 6. Train MC Dropout Model
# ---------------------------------
epoch_losses=[]

epochs = 5

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)
    epoch_losses.append(average_loss)
    print(
        f"Epoch [{epoch + 1}/{epochs}], "
        f"Loss: {average_loss:.4f}"
    )

print("MC Dropout training completed!")

# ---------------------------------
# 7. Save MC Dropout Model
# ---------------------------------

torch.save(
    model.state_dict(),
    "mc_dropout_model.pth"
)

print("MC Dropout model saved!")

# ---------------------------------
# 8. Normal Softmax Predictions
# ---------------------------------

def get_softmax_probabilities(loader):

    model.eval()
    all_probabilities = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            all_probabilities.append(probabilities.cpu())
            all_labels.append(labels)

    return torch.cat(all_probabilities), torch.cat(all_labels)


val_probs, _ = get_softmax_probabilities(val_loader)

known_probs, known_labels = get_softmax_probabilities(
    known_test_loader
)

unknown_probs, unknown_labels = get_softmax_probabilities(
    unknown_test_loader
)

# ---------------------------------
# 9. Softmax Confidence
# ---------------------------------

val_confidence = val_probs.max(dim=1).values

known_confidence = known_probs.max(dim=1).values
unknown_confidence = unknown_probs.max(dim=1).values

# Calibrate threshold using known validation data
softmax_threshold = torch.quantile(
    val_confidence, 0.05
).item()

print("Softmax threshold:", softmax_threshold)

# ---------------------------------
# 10. MC Dropout Predictions
# ---------------------------------

def mc_predict(loader, passes=30):

    model.eval()

    # Keep Dropout active during inference
    model.dropout.train()

    all_passes = []

    for pass_number in range(passes):

        pass_probabilities = []

        with torch.no_grad():

            for images, labels in loader:

                images = images.to(device)

                outputs = model(images)

                probabilities = torch.softmax(
                    outputs, dim=1
                )

                pass_probabilities.append(
                    probabilities.cpu()
                )

        all_passes.append(
            torch.cat(pass_probabilities)
        )

    return torch.stack(all_passes)


# ---------------------------------
# 11. Calculate Uncertainty
# ---------------------------------

def calculate_uncertainty(mc_probabilities):

    mean_probabilities = mc_probabilities.mean(dim=0)

    predictive_entropy = -(
        mean_probabilities *
        torch.log(mean_probabilities + 1e-8)
    ).sum(dim=1)

    individual_entropy = -(
        mc_probabilities *
        torch.log(mc_probabilities + 1e-8)
    ).sum(dim=2)

    expected_entropy = individual_entropy.mean(dim=0)

    mutual_information = (
        predictive_entropy - expected_entropy
    ).clamp(min=0)

    return (
        mean_probabilities,
        predictive_entropy,
        expected_entropy,
        mutual_information
    )


print("Calculating validation uncertainty...")

val_mc = mc_predict(val_loader)

_, val_entropy, val_expected_entropy, val_mi = (
    calculate_uncertainty(val_mc)
)

print("Calculating known test uncertainty...")

known_mc = mc_predict(known_test_loader)

(
    known_mean_probs,
    known_entropy,
    known_expected_entropy,
    known_mi
) = calculate_uncertainty(known_mc)

print("Calculating unknown test uncertainty...")

unknown_mc = mc_predict(unknown_test_loader)

(
    unknown_mean_probs,
    unknown_entropy,
    unknown_expected_entropy,
    unknown_mi
) = calculate_uncertainty(unknown_mc)

# ---------------------------------
# 12. Calibrate MC Dropout Threshold
# ---------------------------------

mc_threshold = torch.quantile(
    val_mi, 0.95
).item()

print("MC Dropout uncertainty threshold:", mc_threshold)

# ---------------------------------
# 13. Known Digit Accuracy
# ---------------------------------

known_predictions = known_mean_probs.argmax(dim=1)

accuracy = (
    (known_predictions == known_labels).sum().item()
    / len(known_labels)
) * 100

print(f"Known test accuracy: {accuracy:.2f}%")

# ---------------------------------
# 14. Softmax FAR and FRR
# ---------------------------------

softmax_known_rejected = (
    known_confidence < softmax_threshold
)

softmax_unknown_accepted = (
    unknown_confidence >= softmax_threshold
)

softmax_frr = (
    softmax_known_rejected.float().mean().item() * 100
)

softmax_far = (
    softmax_unknown_accepted.float().mean().item() * 100
)

# ---------------------------------
# 15. MC Dropout FAR and FRR
# ---------------------------------

mc_known_rejected = known_mi > mc_threshold

mc_unknown_accepted = unknown_mi <= mc_threshold

mc_frr = (
    mc_known_rejected.float().mean().item() * 100
)

mc_far = (
    mc_unknown_accepted.float().mean().item() * 100
)

# ---------------------------------
# 16. Final Comparison
# ---------------------------------

print("\n========== FINAL COMPARISON ==========")

print("\nSOFTMAX CONFIDENCE")
print(f"Threshold: {softmax_threshold:.6f}")
print(f"FAR: {softmax_far:.2f}%")
print(f"FRR: {softmax_frr:.2f}%")

print("\nMC DROPOUT")
print(f"Threshold: {mc_threshold:.6f}")
print(f"FAR: {mc_far:.2f}%")
print(f"FRR: {mc_frr:.2f}%")

print("\nUNCERTAINTY ANALYSIS")

print(
    "Known predictive entropy:",
    known_entropy.mean().item()
)

print(
    "Unknown predictive entropy:",
    unknown_entropy.mean().item()
)

print(
    "Known expected entropy (aleatoric estimate):",
    known_expected_entropy.mean().item()
)

print(
    "Unknown expected entropy (aleatoric estimate):",
    unknown_expected_entropy.mean().item()
)

print(
    "Known mutual information (epistemic estimate):",
    known_mi.mean().item()
)

print(
    "Unknown mutual information (epistemic estimate):",
    unknown_mi.mean().item()
)

print("\nMC DROPOUT EXPERIMENT COMPLETED!")


# Graph between differnet testing methods and their FAR and FRR values# ---------------------------------
# Training Loss Graph
# ---------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, len(epoch_losses) + 1),
    epoch_losses,
    marker='o'
)

plt.xlabel("Epochs")
plt.ylabel("Training Loss")

plt.title("Training Loss vs Epochs")

plt.grid(True)

plt.savefig("training_loss.png")

plt.show() 
# ---------------------------------
# Known vs Unknown Predictive Entropy
# ---------------------------------

plt.figure(figsize=(7, 5))

plt.bar(
    ["Known Images", "Unknown Images"],
    [known_entropy.mean().item(), unknown_entropy.mean().item()]
)

plt.xlabel("Image Category")
plt.ylabel("Predictive Entropy")
plt.title("Known vs Unknown Predictive Entropy")

plt.grid(axis="y")

plt.savefig("predictive_entropy.png")

plt.show()# ---------------------------------
# Known vs Unknown Mutual Information
# ---------------------------------

plt.figure(figsize=(7, 5))

plt.bar(
    ["Known Images", "Unknown Images"],
    [known_mi.mean().item(), unknown_mi.mean().item()]
)

plt.xlabel("Image Category")
plt.ylabel("Mutual Information")
plt.title("Known vs Unknown Epistemic Uncertainty")

plt.grid(axis="y")

plt.savefig("mutual_information.png")

plt.show()
# ---------------------------------
# FAR vs FRR Comparison
# ---------------------------------

# Convert rates to percentages if stored as fractions
softmax_far_percent = softmax_far * 100 if softmax_far <= 1 else softmax_far
mc_far_percent = mc_far * 100 if mc_far <= 1 else mc_far

softmax_frr_percent = softmax_frr * 100 if softmax_frr <= 1 else softmax_frr
mc_frr_percent = mc_frr * 100 if mc_frr <= 1 else mc_frr

labels = ["FAR", "FRR"]

softmax_values = [softmax_far_percent, softmax_frr_percent]
mc_values = [mc_far_percent, mc_frr_percent]

x = [0, 1]
width = 0.35

plt.figure(figsize=(8, 5))

plt.bar(
    [i - width/2 for i in x],
    softmax_values,
    width,
    label="Softmax"
)

plt.bar(
    [i + width/2 for i in x],
    mc_values,
    width,
    label="MC Dropout"
)

plt.xticks(x, labels)
plt.ylabel("Rate (%)")
plt.title("Softmax vs MC Dropout: FAR and FRR")
plt.legend()
plt.grid(axis="y")

plt.savefig("far_frr_comparison.png")

plt.show()
 