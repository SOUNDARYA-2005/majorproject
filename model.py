import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights

def get_vit_model(num_classes=2):
    weights = ViT_B_16_Weights.IMAGENET1K_V1
    model = vit_b_16(weights=weights)

    # Replace final head for melanoma classification
    in_features = model.heads.head.in_features
    model.heads.head = nn.Linear(in_features, num_classes)

    return model