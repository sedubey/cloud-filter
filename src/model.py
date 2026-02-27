# src/model.py - OPTIMIZED WITH NEW PYTORCH API
import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(Conv2D -> BatchNorm -> ReLU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        # Input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1, bilinear=True):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        # Define factor here
        factor = 2 if bilinear else 1

        # Encoder with increased capacity
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024 // factor)
        
        # Decoder
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        
        self.outc = OutConv(64, n_classes)
        
        # Dropout for regularization (reduced for better training)
        self.dropout = nn.Dropout2d(0.05)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x2 = self.dropout(x2)
        x3 = self.down2(x2)
        x3 = self.dropout(x3)
        x4 = self.down3(x3)
        x4 = self.dropout(x4)
        x5 = self.down4(x4)
        x5 = self.dropout(x5)
        
        x = self.up1(x5, x4)
        x = self.dropout(x)
        x = self.up2(x, x3)
        x = self.dropout(x)
        x = self.up3(x, x2)
        x = self.dropout(x)
        x = self.up4(x, x1)
        
        logits = self.outc(x)
        return logits  # No sigmoid - using BCEWithLogitsLoss

class CloudDetector:
    def __init__(self, config):
        self.config = config
        self.model = UNet(n_channels=3, n_classes=1).to(config.DEVICE)
        
        # Loss function weights
        self.dice_weight = config.DICE_WEIGHT
        self.bce_weight = config.BCE_WEIGHT
        
        # Use appropriate loss based on AMP
        if config.USE_AMP:
            self.criterion_bce = nn.BCEWithLogitsLoss()  # For mixed precision
        else:
            self.criterion_bce = nn.BCELoss()
        
        # Mixed Precision Scaler - NEW API for PyTorch 2.0+
        if config.USE_AMP:
            self.scaler = torch.amp.GradScaler('cuda')  # New API
        else:
            self.scaler = None
        
        # Optimizer with weight decay
        self.optimizer = torch.optim.AdamW(  # AdamW for better regularization
            self.model.parameters(), 
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
            betas=(0.9, 0.999)
        )
        
        # Cosine annealing scheduler for better convergence
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=config.EPOCHS,
            eta_min=config.LEARNING_RATE * 0.01
        )
    
    def dice_loss(self, pred, target):
        """Dice coefficient loss with smoothing"""
        smooth = 1e-7
        intersection = (pred * target).sum()
        dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
        return 1 - dice
    
    def train_step(self, images, masks):
        """Single training step with mixed precision support"""
        self.optimizer.zero_grad()
        
        if self.config.USE_AMP and self.scaler is not None:
            # Mixed precision forward pass - NEW API
            with torch.amp.autocast('cuda'):
                outputs = self.model(images)
                
                # Apply sigmoid for dice loss calculation
                outputs_sigmoid = torch.sigmoid(outputs)
                
                # BCEWithLogitsLoss takes logits (no sigmoid needed)
                bce_loss = self.criterion_bce(outputs, masks)
                
                # Dice loss needs probabilities (sigmoid)
                dice_loss = self.dice_loss(outputs_sigmoid, masks)
                
                # Combined loss
                loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss
            
            # Scaled backward pass
            self.scaler.scale(loss).backward()
            
            # Gradient clipping for stability
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Regular training
            outputs = self.model(images)
            outputs_sigmoid = torch.sigmoid(outputs)
            bce_loss = self.criterion_bce(outputs_sigmoid, masks)
            dice_loss = self.dice_loss(outputs_sigmoid, masks)
            loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss
            
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
        
        return loss.item()
    
    def save(self, path):
        """Save model with training state"""
        torch.save({
            'epoch': 0,  # Can track epochs if continuing training
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'config': {
                'dice_weight': self.dice_weight,
                'bce_weight': self.bce_weight,
            }
        }, path)
        print(f"✅ Model saved to {path}")
    
    def load(self, path):
        """Load model with training state"""
        checkpoint = torch.load(path, map_location=self.config.DEVICE)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state if continuing training
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Load scheduler state
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Load scaler state
        if 'scaler_state_dict' in checkpoint and self.scaler:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        print(f"✅ Model loaded from {path}")
    
    def predict(self, image_np):
        """Make prediction on a single image (numpy array)"""
        # Convert to tensor
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float().unsqueeze(0)
        image_tensor = image_tensor.to(self.config.DEVICE)
        
        # Predict
        with torch.no_grad():
            output = self.model(image_tensor)
            if self.config.USE_AMP:
                # Using BCEWithLogitsLoss
                pred_prob = torch.sigmoid(output)
            else:
                # Using BCELoss
                pred_prob = output
        
            # Convert to numpy
            pred_np = pred_prob.squeeze().cpu().numpy()
        
        return pred_np