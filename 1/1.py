import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import random


# ???????? CIFAR-10 (??? ???????????? ??? ????????????)
def load_cifar_images(num_images=5):
    transform_raw = transforms.Compose([
        transforms.ToTensor()
    ])

    dataset = datasets.CIFAR10(root='./data', train=True,
                               download=True, transform=transform_raw)

    # ???????? ?? ?????? ??????????? ?? ?????? ???????
    class_names = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    images = []
    labels = []

    for class_idx in range(num_images):
        # ??????? ?????? ??????????? ??????? ??????
        for i, (img, label) in enumerate(dataset):
            if label == class_idx:
                images.append(img)
                labels.append(class_names[class_idx])
                break

    return images, labels


# ???????????
def create_augmentations():
    # ????????? ???????????
    augmentations = {
        'Original': transforms.Compose([transforms.ToTensor()]),

        'RandomCrop': transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor()
        ]),

        'HorizontalFlip': transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor()
        ]),

        'ColorJitter': transforms.Compose([
            transforms.ToPILImage(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
            transforms.ToTensor()
        ]),

        'Rotation': transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomRotation(15),
            transforms.ToTensor()
        ]),

        'Grayscale': transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomGrayscale(p=1.0),
            transforms.ToTensor()
        ])
    }

    # ??????????????? ???????????
    combined = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.RandomRotation(15),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor()
    ])

    augmentations['All'] = combined
    return augmentations


def visualize_augmentations():
    # ????????? ???????????
    images, labels = load_cifar_images(5)

    # ??????? ???????????
    augmentations = create_augmentations()

    # ????????????
    fig = plt.figure(figsize=(20, 12))

    for img_idx, (image, label) in enumerate(zip(images, labels)):
        # ????????
        ax = plt.subplot(6, 6, img_idx * 6 + 1)
        img_np = image.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np, 0, 1)
        plt.imshow(img_np)
        plt.title(f'{label}\nOriginal', fontsize=10)
        plt.axis('off')

        # ?????? ???????????
        for aug_idx, (aug_name, aug_transform) in enumerate(augmentations.items()):
            if aug_name != 'Original':
                augmented = aug_transform(image)
                ax = plt.subplot(6, 6, img_idx * 6 + 1 + aug_idx)
                img_np = augmented.permute(1, 2, 0).numpy()
                img_np = np.clip(img_np, 0, 1)
                plt.imshow(img_np)
                plt.title(aug_name, fontsize=9)
                plt.axis('off')

    plt.suptitle('??????????? ??????????? torchvision (CIFAR-10)', fontsize=16)
    plt.tight_layout()
    plt.show()


# ?????????????: ?????????? ???????????
def augmentation_stats():
    print("=== ?????????? ??????????? ===")

    dataset = datasets.CIFAR10(root='./data', train=True,
                               download=True, transform=transforms.ToTensor())

    # ??????????? ????????????
    transform_aug = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.RandomRotation(15),
        transforms.RandomGrayscale(0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    augmented_dataset = datasets.CIFAR10(root='./data', train=True,
                                         transform=transform_aug)

    print(f"?????? ????????: {len(dataset):,} ???????????")
    print(f"??????????? ?????? ? ?????????????: ??????????? (online)")
    print("\n????????? ???????????:")
    print("- RandomCrop: padding=4 (?????????? ?? 25%)")
    print("- HorizontalFlip: p=0.5")
    print("- ColorJitter: brightness/contrast/saturation=0.4, hue=0.1")
    print("- Rotation: ?15?")
    print("- Grayscale: p=0.2")


if __name__ == '__main__':
    visualize_augmentations()
    augmentation_stats()