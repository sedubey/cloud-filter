# src/train.py - OPTIMIZED FOR RTX 5060
import torch
import torch.nn as nn
import cv2
import numpy as np
import json
import random
import time
import warnings
from pathlib import Path
from tqdm import tqdm

# Suppress warnings
warnings.filterwarnings("ignore", message=".*sm_120.*")

# Import from same directory
from config import config
from model import CloudDetector

def load_labeled_data(labels_file='working_labels.json', max_images=None):
    """Load manually labeled data"""
    if not Path(labels_file).exists():
        print(f"Error: {labels_file} not found. Run quick_label.py first!")
        return None, None
    
    with open(labels_file, 'r') as f:
        labels = json.load(f)
    
    # Handle max_images being None
    if max_images is None:
        print(f"Loading {len(labels)} labeled images...")
    else:
        print(f"Loading {min(len(labels), max_images)} labeled images...")
    
    images = []
    masks = []
    
    # Handle slicing when max_images is None
    items_to_load = list(labels.items())
    if max_images is not None:
        items_to_load = items_to_load[:max_images]
    
    print(f"Total available: {len(items_to_load)} images")
    
    for img_path, mask_path in items_to_load:
        img_path = Path(img_path)
        mask_path = Path(mask_path)
        
        if not img_path.exists() or not mask_path.exists():
            print(f"Warning: Missing file - {img_path} or {mask_path}")
            continue
            
        try:
            # Load image
            if img_path.suffix in ['.tif', '.tiff']:
                import rasterio
                with rasterio.open(img_path) as src:
                    img = src.read([1, 2, 3])  # RGB
                    img = np.transpose(img, (1, 2, 0))
            else:
                img = cv2.imread(str(img_path))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Load mask
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            
            if img is None or mask is None:
                print(f"Warning: Could not load {img_path.name}")
                continue
            
            # Resize
            img = cv2.resize(img, (config.IMAGE_SIZE, config.IMAGE_SIZE))
            mask = cv2.resize(mask, (config.IMAGE_SIZE, config.IMAGE_SIZE))
            
            # Normalize
            img = img.astype(np.float32) / 255.0
            mask = mask.astype(np.float32) / 255.0
            
            images.append(img)
            masks.append(mask[..., np.newaxis])  # Add channel dimension
            
        except Exception as e:
            print(f"Error loading {img_path.name}: {e}")
            continue
    
    if not images:
        print("No images loaded successfully!")
        return None, None
    
    print(f"✓ Successfully loaded {len(images)} images")
    
    # Calculate class weights for imbalanced data
    total_pixels = np.prod(masks[0].shape) * len(masks)
    cloud_pixels = np.sum([np.sum(mask > 0.5) for mask in masks])
    cloud_ratio = cloud_pixels / total_pixels
    
    print(f"📊 Cloud pixel ratio: {cloud_ratio:.3%}")
    
    return np.array(images), np.array(masks)

def create_data_loaders(images, masks, train_ratio=0.8, val_ratio=0.2):
    """Split data into train/val"""
    n_total = len(images)
    indices = list(range(n_total))
    random.shuffle(indices)
    
    # Calculate split indices correctly
    train_idx = int(n_total * train_ratio)
    val_idx = train_idx + int(n_total * val_ratio)
    
    # Make sure we don't exceed total
    val_idx = min(val_idx, n_total)
    
    train_indices = indices[:train_idx]
    val_indices = indices[train_idx:val_idx]
    
    # Convert to tensors
    train_images = torch.from_numpy(images[train_indices]).permute(0, 3, 1, 2).float()
    train_masks = torch.from_numpy(masks[train_indices]).permute(0, 3, 1, 2).float()
    
    val_images = torch.from_numpy(images[val_indices]).permute(0, 3, 1, 2).float()
    val_masks = torch.from_numpy(masks[val_indices]).permute(0, 3, 1, 2).float()
    
    print(f"Training set: {len(train_images)} images")
    print(f"Validation set: {len(val_images)} images")
    
    # Debug info
    if len(val_images) == 0:
        print(f"⚠️ WARNING: Validation set is empty!")
    
    return (train_images, train_masks), (val_images, val_masks)

def augment_data(images, masks, prob=0.5):
    """Apply data augmentation to batch"""
    import torchvision.transforms.functional as F
    
    augmented_images = []
    augmented_masks = []
    
    for img, mask in zip(images, masks):
        img_aug = img.clone()
        mask_aug = mask.clone()
        
        # Random horizontal flip
        if random.random() < prob:
            img_aug = F.hflip(img_aug)
            mask_aug = F.hflip(mask_aug)
        
        # Random vertical flip  
        if random.random() < prob:
            img_aug = F.vflip(img_aug)
            mask_aug = F.vflip(mask_aug)
        
        # Random rotation (0, 90, 180, 270 degrees)
        if random.random() < prob:
            angle = random.choice([0, 90, 180, 270])
            img_aug = F.rotate(img_aug, angle)
            mask_aug = F.rotate(mask_aug, angle)
        
        # Random brightness/contrast (only for images)
        if random.random() < prob:
            brightness = random.uniform(0.9, 1.1)  # Smaller range for stability
            contrast = random.uniform(0.9, 1.1)
            img_aug = F.adjust_brightness(img_aug, brightness)
            img_aug = F.adjust_contrast(img_aug, contrast)
        
        augmented_images.append(img_aug)
        augmented_masks.append(mask_aug)
    
    return torch.stack(augmented_images), torch.stack(augmented_masks)

def calculate_metrics(pred, target):
    """Calculate IoU, Precision, Recall, F1"""
    pred_bin = (pred > 0.5).float()
    
    # Intersection and Union
    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum() - intersection
    iou = (intersection / (union + 1e-7)).item()
    
    # Precision, Recall, F1
    true_positives = intersection
    false_positives = pred_bin.sum() - intersection
    false_negatives = target.sum() - intersection
    
    precision = true_positives / (true_positives + false_positives + 1e-7)
    recall = true_positives / (true_positives + false_negatives + 1e-7)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
    
    return {
        'iou': iou,
        'precision': precision.item(),
        'recall': recall.item(),
        'f1': f1.item()
    }

def main():
    print("="*60)
    print("TRAINING CLOUD DETECTION MODEL - OPTIMIZED")
    print("="*60)
    
    # Load data
    images, masks = load_labeled_data()
    if images is None:
        return
    
    # Create train/val split
    (train_images, train_masks), (val_images, val_masks) = create_data_loaders(
        images, masks, 
        train_ratio=config.TRAIN_SPLIT,
        val_ratio=config.VAL_SPLIT
    )
    
    # Move to device
    train_images = train_images.to(config.DEVICE)
    train_masks = train_masks.to(config.DEVICE)
    val_images = val_images.to(config.DEVICE)
    val_masks = val_masks.to(config.DEVICE)
    
    # Initialize model
    detector = CloudDetector(config)
    
    # Load pre-trained model if exists (continue training)
    if Path(config.MODEL_SAVE_PATH).exists():
        print(f"📂 Loading existing model from {config.MODEL_SAVE_PATH}")
        try:
            detector.load(config.MODEL_SAVE_PATH)
            print("✅ Loaded successfully - continuing training")
            # Reduce LR for fine-tuning
            for param_group in detector.optimizer.param_groups:
                param_group['lr'] = config.LEARNING_RATE * 0.5
        except Exception as e:
            print(f"⚠️ Could not load model: {e}")
            print("Starting fresh training...")
    
    # Training loop with early stopping
    print(f"\n🚀 Starting training for {config.EPOCHS} epochs...")
    print(f"📊 Training on: {len(train_images)} images")
    print(f"📊 Validating on: {len(val_images)} images")
    print(f"🎯 Using augmentation: {config.USE_AUGMENTATION}")
    print(f"⚡ Mixed Precision: {config.USE_AMP}")
    print(f"🎯 Batch Size: {config.BATCH_SIZE}")
    
    best_val_loss = float('inf')
    best_val_iou = 0.0
    patience_counter = 0
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_iou': [],
        'val_f1': []
    }
    
    for epoch in range(config.EPOCHS):
        start_time = time.time()
        
        # Learning rate warmup (first 5 epochs)
        if epoch < 5 and not Path(config.MODEL_SAVE_PATH).exists():
            warmup_factor = (epoch + 1) / 5
            for param_group in detector.optimizer.param_groups:
                param_group['lr'] = config.LEARNING_RATE * warmup_factor
        
        # Train
        detector.model.train()
        epoch_train_loss = 0
        train_batches = 0
        
        train_progress = tqdm(range(0, len(train_images), config.BATCH_SIZE), 
                             desc=f"Epoch {epoch+1}/{config.EPOCHS}")
        
        for i in train_progress:
            batch_images = train_images[i:i+config.BATCH_SIZE]
            batch_masks = train_masks[i:i+config.BATCH_SIZE]
            
            # Apply augmentation
            if config.USE_AUGMENTATION and random.random() < config.AUGMENT_PROB:
                batch_images, batch_masks = augment_data(
                    batch_images, batch_masks, prob=0.7
                )
            
            loss = detector.train_step(batch_images, batch_masks)
            epoch_train_loss += loss
            train_batches += 1
            
            train_progress.set_postfix({
                "batch_loss": f"{loss:.4f}",
                "lr": f"{detector.optimizer.param_groups[0]['lr']:.6f}"
            })
        
        # Validate
        detector.model.eval()
        epoch_val_loss = 0
        val_metrics = {'iou': 0, 'precision': 0, 'recall': 0, 'f1': 0}
        val_batches = 0
        
        with torch.no_grad():
            for i in range(0, len(val_images), config.BATCH_SIZE):
                batch_images = val_images[i:i+config.BATCH_SIZE]
                batch_masks = val_masks[i:i+config.BATCH_SIZE]
                
                outputs = detector.model(batch_images)
                
                # Apply sigmoid to get probabilities
                outputs_prob = torch.sigmoid(outputs)
                
                # Calculate loss
                if config.USE_AMP:
                    loss = detector.criterion_bce(outputs, batch_masks)
                else:
                    loss = detector.criterion_bce(outputs_prob, batch_masks)
                
                epoch_val_loss += loss.item()
                
                # Calculate metrics on probabilities
                metrics = calculate_metrics(outputs_prob, batch_masks)
                for k in val_metrics.keys():
                    val_metrics[k] += metrics[k]
                
                val_batches += 1
        
        # Calculate averages
        avg_train_loss = epoch_train_loss / max(1, train_batches)
        avg_val_loss = epoch_val_loss / max(1, val_batches)
        
        for k in val_metrics.keys():
            val_metrics[k] /= max(1, val_batches)
        
        epoch_time = time.time() - start_time
        
        # Store history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_iou'].append(val_metrics['iou'])
        history['val_f1'].append(val_metrics['f1'])
        
        # Print epoch results
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{config.EPOCHS} ({epoch_time:.1f}s)")
        print(f"{'-'*50}")
        print(f"Train Loss:    {avg_train_loss:.4f}")
        print(f"Val Loss:      {avg_val_loss:.4f}")
        print(f"Val IoU:       {val_metrics['iou']:.4f}  (Target: >0.85)")
        print(f"Val Precision: {val_metrics['precision']:.4f}")
        print(f"Val Recall:    {val_metrics['recall']:.4f}")
        print(f"Val F1:        {val_metrics['f1']:.4f}")
        print(f"{'='*50}")
        
        # Save best model based on IoU
        if val_metrics['iou'] > best_val_iou:
            best_val_iou = val_metrics['iou']
            best_val_loss = avg_val_loss
            detector.save(config.MODEL_SAVE_PATH)
            print(f"💾 Saved best model (IoU: {val_metrics['iou']:.4f}, Loss: {avg_val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"⏳ No improvement ({patience_counter}/{config.PATIENCE})")
        
        # Early stopping
        if patience_counter >= config.PATIENCE:
            print(f"\n🛑 Early stopping triggered after {epoch+1} epochs")
            break
        
        # Learning rate scheduling
        if (epoch + 1) % config.SCHEDULER_STEP == 0:
            old_lr = detector.optimizer.param_groups[0]['lr']
            detector.scheduler.step()
            new_lr = detector.optimizer.param_groups[0]['lr']
            if new_lr < old_lr:
                print(f"📉 Learning rate reduced: {old_lr:.6f} → {new_lr:.6f}")
                patience_counter = 0  # Reset patience on LR reduction
    
    # Final results
    print("\n" + "="*60)
    print("🎉 TRAINING COMPLETE!")
    print("="*60)
    
    if Path(config.MODEL_SAVE_PATH).exists():
        file_size = Path(config.MODEL_SAVE_PATH).stat().st_size / (1024*1024)
        print(f"📁 Best model saved to: {config.MODEL_SAVE_PATH} ({file_size:.1f} MB)")
    
    print(f"📊 Best validation loss: {best_val_loss:.4f}")
    print(f"📊 Best validation IoU: {best_val_iou:.4f}")
    
    # Plot training history if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.plot(history['train_loss'], label='Train')
        plt.plot(history['val_loss'], label='Val')
        plt.title('Loss')
        plt.legend()
        
        plt.subplot(1, 3, 2)
        plt.plot(history['val_iou'])
        plt.title('Validation IoU')
        plt.axhline(y=0.85, color='r', linestyle='--', label='Target')
        
        plt.subplot(1, 3, 3)
        plt.plot(history['val_f1'])
        plt.title('Validation F1 Score')
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        print(f"\n📈 Training history saved to: training_history.png")
    except:
        pass
    
    print("\n✅ Ready to use for filtering!")
    print("   Run: python filter.py ../data/planet_images")

if __name__ == "__main__":
    main()