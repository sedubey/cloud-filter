# src/config.py - REVERT TO WORKING SETTINGS
import torch
import os

class Config:
    """Configuration that gave 0.67 IoU"""
    
    # Data paths
    DATA_PATH = "../data/planet_images"
    MODEL_SAVE_PATH = "cloud_model.pth"
    
    # GPU settings (what worked)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IMAGE_SIZE = 256
    
    # Batch size that worked
    BATCH_SIZE = 8  # This gave us 0.67 IoU
    
    # Learning rate that worked
    LEARNING_RATE = 0.0001  # Lower LR for stability
    EPOCHS = 50
    
    # Loss weights from 0.67 IoU run
    DICE_WEIGHT = 1.0
    BCE_WEIGHT = 0.0
    
    # Cloud filter thresholds
    CLEAR_THRESHOLD = 0.20    # <20% for clear
    USABLE_THRESHOLD = 0.40   # <40% for usable
    
    # Training splits
    TRAIN_SPLIT = 0.8
    VAL_SPLIT = 0.2
    
    # Simple training - no fancy features
    USE_AUGMENTATION = True
    AUGMENT_PROB = 0.5
    PATIENCE = 10
    WEIGHT_DECAY = 1e-5
    SCHEDULER_STEP = 20
    
    # Disable mixed precision (caused issues)
    USE_AMP = False
    
    COLORS = {
        'clear': (0, 255, 0),
        'usable': (255, 255, 0),
        'cloudy': (255, 0, 0)
    }

config = Config()
print(f"🚀 Using device: {config.DEVICE}")
print(f"📁 Data path: {config.DATA_PATH}")
print(f"🎯 Reverting to settings that gave 0.67 IoU")
print(f"📦 Batch Size: {config.BATCH_SIZE}")
print(f"📉 Learning Rate: {config.LEARNING_RATE}")
print(f"⚖️ Loss: Dice only")