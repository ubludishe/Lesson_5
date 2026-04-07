import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"???????????? ??????????: {device}")

# 1. ?????????? ?????? (224x224 ??? ResNet)
train_transform = transforms.Compose([
    transforms.RandomCrop(224, padding=28),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# CIFAR-10
train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                             download=True, transform=train_transform)
test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                            download=True, transform=test_transform)

# ????????? train ?? train/val (45k/15k)
train_size = 45000
val_size = 5000
train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)

class_names = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
num_classes = 10

print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")


# 2. ?????? RESNET18
def create_resnet18(num_classes=10, strategy='finetune'):
    model = torchvision.models.resnet18(weights='IMAGENET1K_V1')

    # ???????? ????????? ????
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    if strategy == 'feature_extraction':
        # ???????????? ??? ????? fc
        for param in model.parameters():
            param.requires_grad = False
        for param in model.fc.parameters():
            param.requires_grad = True
        print("?????????: Feature Extraction (?????????? backbone)")

    elif strategy == 'finetune':
        # ????????????? ????????? ????
        for param in model.layer4.parameters():
            param.requires_grad = True
        for param in model.fc.parameters():
            param.requires_grad = True
        print("?????????: Fine-tuning (layer4 + fc)")

    return model.to(device)


# 3. ??????? ????????
def train_epoch(model, loader, optimizer, criterion, mode='train'):
    model.train() if mode == 'train' else model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad() if mode == 'val' else torch.enable_grad():
        for data, target in tqdm(loader, desc=f"{mode.upper()}"):
            data, target = data.to(device), target.to(device)

            if mode == 'train':
                optimizer.zero_grad()

            output = model(data)
            loss = criterion(output, target)

            if mode == 'train':
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            running_loss += loss.item() * data.size(0)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

    avg_loss = running_loss / total
    accuracy = 100. * correct / total
    return avg_loss, accuracy


# 4. ???????? ???? ????????
def train_model(model, train_loader, val_loader, epochs=20, lr=1e-3, strategy='finetune'):
    criterion = nn.CrossEntropyLoss()

    if strategy == 'feature_extraction':
        optimizer = torch.optim.Adam(model.fc.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    print(f"\n???????? ???????? ({strategy})...")
    print(f"Learning rate: {lr}")

    best_val_acc = 0
    for epoch in range(epochs):
        start_time = time.time()

        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, 'train')
        # Val
        val_loss, val_acc = train_epoch(model, val_loader, optimizer, criterion, 'val')

        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        # ?????????? ?????? ??????
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_resnet18_cifar10.pth')

        epoch_time = time.time() - start_time

        print(f"Epoch {epoch + 1:2d}/{epochs}: "
              f"Train Loss: {train_loss:.3f} Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.3f} Acc: {val_acc:.1f}% | "
              f"Time: {epoch_time:.1f}s")

    print(f"?????? Val ????????: {best_val_acc:.1f}%")
    return train_losses, val_losses, train_accs, val_accs


# 5. ????????????
def test_model(model, test_loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in tqdm(test_loader, desc="Test"):
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

    accuracy = 100. * correct / total
    print(f"Test Accuracy: {accuracy:.1f}%")
    return accuracy


# 6. ????????????
def plot_training_history(train_losses, val_losses, train_accs, val_accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Loss
    ax1.plot(train_losses, label='Train Loss', linewidth=2)
    ax1.plot(val_losses, label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training History: Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(train_accs, label='Train Acc', linewidth=2)
    ax2.plot(val_accs, label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training History: Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('resnet18_training_history.png', dpi=300, bbox_inches='tight')
    plt.show()


# ???????? ???????????
if __name__ == '__main__':
    # ????????? 1: Feature Extraction
    print("\n" + "=" * 60)
    print("1. FEATURE EXTRACTION")
    print("=" * 60)
    model_fe = create_resnet18(strategy='feature_extraction')
    train_l_fe, val_l_fe, train_a_fe, val_a_fe = train_model(
        model_fe, train_loader, val_loader, epochs=15, lr=1e-3, strategy='feature_extraction')

    test_acc_fe = test_model(model_fe, test_loader)

    # ????????? 2: Fine-tuning (????????????? ?????? ?????)
    print("\n" + "=" * 60)
    print("2. FINE-TUNING")
    print("=" * 60)
    model_ft = create_resnet18(strategy='finetune')
    train_l_ft, val_l_ft, train_a_ft, val_a_ft = train_model(
        model_ft, train_loader, val_loader, epochs=20, lr=3e-4, strategy='finetune')

    test_acc_ft = test_model(model_ft, test_loader)

    # ????????????
    plot_training_history(train_l_fe, val_l_fe, train_a_fe, val_a_fe)
    plot_training_history(train_l_ft, val_l_ft, train_a_ft, val_a_ft)

    # ????????? ???????????
    print("\n" + "=" * 60)
    print("????????? ?????????")
    print("=" * 60)
    print(f"Feature Extraction: Test {test_acc_fe:.1f}%")
    print(f"Fine-tuning:        Test {test_acc_ft:.1f}%")
    print(f"???????:            {test_acc_ft - test_acc_fe:+.1f}%")