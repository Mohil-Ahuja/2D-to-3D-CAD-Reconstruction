import torch
import torch.nn as nn
import torchvision.models as models

class ViewEncoder(nn.Module):
    """
    CNN Encoder for a single orthographic view.
    Uses a pretrained ResNet18 backbone, modified for 1-channel grayscale input.
    """
    def __init__(self, output_dim=512, pretrained=True):
        super().__init__()
        
        # Load ResNet18
        if pretrained:
            resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        else:
            resnet = models.resnet18(weights=None)
            
        # Modify first conv layer to accept 1 channel (grayscale) instead of 3
        original_conv = resnet.conv1
        self.conv1 = nn.Conv2d(
            in_channels=1, 
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size, 
            stride=original_conv.stride,
            padding=original_conv.padding, 
            bias=False
        )
        
        # If pretrained, sum the weights across the RGB channels to initialize the 1-channel conv
        if pretrained:
            self.conv1.weight.data = original_conv.weight.data.sum(dim=1, keepdim=True)
            
        # Copy the rest of the layers except the FC layer
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        
        # Output projection
        # ResNet18 features before FC are 512-dim
        self.fc = nn.Linear(512, output_dim)
        
    def forward(self, x):
        """
        Args:
            x: Tensor of shape [B, 1, H, W]
        Returns:
            Tensor of shape [B, output_dim]
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x


class MultiViewEncoder(nn.Module):
    """
    Encodes 3 views independently, then fuses them into a single embedding.
    """
    def __init__(self, view_dim=512, fused_dim=512, pretrained=True):
        super().__init__()
        
        # We share weights across views
        self.encoder = ViewEncoder(output_dim=view_dim, pretrained=pretrained)
        
        # Fusion layer (3 views * view_dim -> fused_dim)
        self.fusion = nn.Sequential(
            nn.Linear(view_dim * 3, view_dim * 2),
            nn.ReLU(),
            nn.Linear(view_dim * 2, fused_dim),
            nn.LayerNorm(fused_dim)
        )
        
    def forward(self, views):
        """
        Args:
            views: Tensor of shape [B, 3, H, W] (Front, Top, Right)
        Returns:
            fused_emb: Tensor of shape [B, fused_dim]
        """
        # Split views [B, 3, H, W] -> 3 x [B, 1, H, W]
        front = views[:, 0:1, :, :]
        top   = views[:, 1:2, :, :]
        right = views[:, 2:3, :, :]
        
        # Encode each view
        # Shape: [B, view_dim]
        emb_front = self.encoder(front)
        emb_top   = self.encoder(top)
        emb_right = self.encoder(right)
        
        # Concatenate
        # Shape: [B, view_dim * 3]
        concat = torch.cat([emb_front, emb_top, emb_right], dim=-1)
        
        # Fuse
        # Shape: [B, fused_dim]
        fused = self.fusion(concat)
        
        return fused
