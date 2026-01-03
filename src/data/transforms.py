import torchvision.transforms as transforms

from torchvision import transforms


def get_augmentation(split='train'):
    """
    Image transformations for chest X-rays, aligned with BioViL:
    - Resize and center-crop to 512×512
    - Light augmentations during training
    """
    image_size = 512
    if split == 'train':
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.RandomAffine(
                degrees=5, translate=(0.02, 0.02), scale=(0.95, 1.05)
            ),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
    else:  # val/test
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])