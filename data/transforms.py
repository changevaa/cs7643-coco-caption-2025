from torchvision import transforms

def build_coco_transform(image_size=224, normalize=True):
    transform_list = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ]

    if normalize:
            # Standard ImageNet normalization (used by ResNet, ViT, and CLIP)
            transform_list.append(
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                )
            )
            
    return transforms.Compose(transform_list)
