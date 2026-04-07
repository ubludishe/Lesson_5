import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torchvision.utils import save_image
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image, ImageFilter
import random
from datetime import datetime


class AugmentationPipeline:
    def __init__(self):
        self.augmentations = {}

    def add_augmentation(self, name, aug):
        self.augmentations[name] = aug
        print(f"????????? ???????????: {name}")

    def remove_augmentation(self, name):
        if name in self.augmentations:
            del self.augmentations[name]
            print(f"??????? ???????????: {name}")
        else:
            print(f"??????????? '{name}' ?? ???????")

    def apply(self, image):
        img = image
        for name, aug in self.augmentations.items():
            try:
                img = aug(img)
            except Exception as e:
                print(f"?????? ? {name}: {e}")
                continue
        return img

    def get_augmentations(self):
        return list(self.augmentations.keys())

    def clear(self):
        self.augmentations.clear()
        print("Pipeline ??????")

    def __len__(self):
        return len(self.augmentations)

    def __str__(self):
        return f"AugmentationPipeline({len(self)} ???????????: {self.get_augmentations()})"


# ????????? ??????????? (??? ???????????? Transform)
class RandomGaussianBlur:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            pil_img = transforms.ToPILImage()(img)
            kernel = random.choice([3, 5, 7])
            if kernel % 2 == 0:
                kernel += 1
            sigma = kernel / 6.0
            blurred = pil_img.filter(ImageFilter.GaussianBlur(radius=sigma))
            return transforms.ToTensor()(blurred)
        return img


class RandomPerspectiveWarp:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            return transforms.RandomPerspective(distortion_scale=0.2, p=1.0)(img)
        return img


# ????????????
def create_light_pipeline():
    pipeline = AugmentationPipeline()
    pipeline.add_augmentation('flip', transforms.RandomHorizontalFlip(p=0.5))
    pipeline.add_augmentation('crop', transforms.RandomCrop(32, padding=2))
    return pipeline


def create_medium_pipeline():
    pipeline = AugmentationPipeline()
    pipeline.add_augmentation('flip', transforms.RandomHorizontalFlip(p=0.5))
    pipeline.add_augmentation('crop', transforms.RandomCrop(32, padding=4))
    pipeline.add_augmentation('jitter', transforms.ColorJitter(0.2, 0.2, 0.2, 0.1))
    pipeline.add_augmentation('rot', transforms.RandomRotation(10))
    return pipeline


def create_heavy_pipeline():
    pipeline = AugmentationPipeline()
    pipeline.add_augmentation('flip', transforms.RandomHorizontalFlip(p=0.5))
    pipeline.add_augmentation('crop', transforms.RandomCrop(32, padding=4))
    pipeline.add_augmentation('jitter', transforms.ColorJitter(0.4, 0.4, 0.4, 0.1))
    pipeline.add_augmentation('rot', transforms.RandomRotation(15))
    pipeline.add_augmentation('blur', RandomGaussianBlur(p=0.3))
    pipeline.add_augmentation('perspective', RandomPerspectiveWarp(p=0.3))
    pipeline.add_augmentation('grayscale', transforms.RandomGrayscale(p=0.2))
    return pipeline


# ???????? ????????
def load_sample_images(num_per_class=2):
    dataset = datasets.CIFAR10(root='./data', train=True, download=True,
                               transform=transforms.ToTensor())
    class_names = ['plane', 'car', 'bird', 'cat', 'deer']

    samples = {}
    for class_idx, class_name in enumerate(class_names):
        class_samples = []
        for img, label in dataset:
            if label == class_idx:
                class_samples.append(img)
            if len(class_samples) == num_per_class:
                break
        samples[class_name] = class_samples
    return samples


# ?????????? ? ??????????
def apply_and_save_pipelines():
    configs = {
        'light': create_light_pipeline(),
        'medium': create_medium_pipeline(),
        'heavy': create_heavy_pipeline()
    }

    samples = load_sample_images(num_per_class=3)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f'./augmentation_results_{timestamp}'
    os.makedirs(output_dir, exist_ok=True)

    print(f"?????????? ?: {output_dir}")

    for config_name, pipeline in configs.items():
        print(f"\n{config_name.upper()} ({len(pipeline)} ???????????)")
        print(f"???????????: {pipeline.get_augmentations()}")

        config_dir = os.path.join(output_dir, config_name)
        os.makedirs(config_dir, exist_ok=True)

        for class_name, images in samples.items():
            class_dir = os.path.join(config_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)

            for i, original_img in enumerate(images):
                save_image(original_img, os.path.join(class_dir, f'original_{i}.png'))
                aug_img = pipeline.apply(original_img)
                save_image(aug_img, os.path.join(class_dir, f'augmented_{i}.png'))

    return output_dir, configs


# ????????????
def visualize_pipelines():
    configs = {
        'Light': create_light_pipeline(),
        'Medium': create_medium_pipeline(),
        'Heavy': create_heavy_pipeline()
    }

    samples = load_sample_images(num_per_class=1)
    first_img = next(iter(samples.values()))[0]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # ????????
    img_np = first_img.permute(1, 2, 0).numpy()
    img_np = np.clip(img_np, 0, 1)
    axes[0].imshow(img_np)
    axes[0].set_title('Original')
    axes[0].axis('off')

    # ????????????
    for idx, (name, pipeline) in enumerate(configs.items(), 1):
        aug_img = pipeline.apply(first_img)
        img_np = aug_img.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np, 0, 1)
        axes[idx].imshow(img_np)
        axes[idx].set_title(f'{name}\n({len(pipeline)})')
        axes[idx].axis('off')

    plt.suptitle('????????? ???????????? AugmentationPipeline')
    plt.tight_layout()
    plt.savefig('pipeline_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    print("AugmentationPipeline ????????????")

    # ???? ???????
    pipeline = AugmentationPipeline()
    pipeline.add_augmentation('flip', transforms.RandomHorizontalFlip())
    print(pipeline)
    pipeline.remove_augmentation('flip')
    print(pipeline)

    # ??????
    output_dir, configs = apply_and_save_pipelines()
    visualize_pipelines()

    print(f"\n??????! ??????????: {output_dir}")