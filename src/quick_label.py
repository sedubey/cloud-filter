# working_label.py - FIXED with duplicate prevention
import json
import numpy as np
import random
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import warnings
warnings.filterwarnings('ignore')

# Location info
LOCATION_INFO = {
    "mendenhall": {"name": "ALASKA ❄️ (Snow - be careful!)", "color": "#3498db"},
    "mojave": {"name": "MOJAVE 🏜️ (Sand - be careful!)", "color": "#e74c3c"}, 
    "amazon": {"name": "AMAZON 🌳 (Easy - clouds are white)", "color": "#27ae60"}
}

class WorkingLabeler:
    """Working labeler with functional buttons"""
    
    def __init__(self):
        self.image_path = None
        self.location = None
        self.image = None
        self.mask = None
        self.fig = None
        self.ax = None
        self.brush_size = 20
        self.drawing = False
        self.last_point = None
        self.result = None  # "saved", "skipped", or None
        
        # Store button references
        self.buttons = {}
        
    def load_image(self, image_path):
        """Load an image"""
        self.image_path = image_path
        
        # Determine location
        self.location = "unknown"
        for loc in LOCATION_INFO.keys():
            if loc in str(image_path):
                self.location = loc
                break
        
        try:
            import rasterio
            with rasterio.open(image_path) as src:
                img = src.read([1, 2, 3])
                img = np.transpose(img, (1, 2, 0))
            
            # Resize for display
            self.image = cv2.resize(img, (256, 256))
            
            # Check if mask already exists
            mask_path = image_path.with_name(image_path.stem + '_mask.png')
            if mask_path.exists():
                # Load existing mask
                existing_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if existing_mask is not None:
                    # Resize to display size
                    self.mask = cv2.resize(existing_mask, (256, 256))
                    print(f"   ⚡ Loaded existing mask for {image_path.name}")
                else:
                    self.mask = np.zeros((256, 256), dtype=np.uint8)
            else:
                self.mask = np.zeros((256, 256), dtype=np.uint8)
            
            return True
            
        except Exception as e:
            print(f"   ❌ Could not load image: {e}")
            return False
    
    def create_interface(self):
        """Create the labeling interface with WORKING buttons"""
        self.fig, self.ax = plt.subplots(figsize=(12, 7))
        
        # Display image with mask overlay
        self._update_display()
        
        # Location badge
        loc_info = LOCATION_INFO.get(self.location, {"name": self.location, "color": "#95a5a6"})
        self.fig.text(0.02, 0.95, f" {loc_info['name']} ", 
                     transform=self.fig.transFigure,
                     fontsize=12, weight='bold',
                     bbox=dict(boxstyle="round,pad=0.4",
                               facecolor=loc_info['color'],
                               edgecolor='white',
                               alpha=0.9),
                     color='white')
        
        # KEY FIX: Create buttons PROPERLY
        # Position: [left, bottom, width, height] in figure coordinates
        self.buttons['skip'] = Button(plt.axes([0.05, 0.02, 0.12, 0.05]), '⏭️ Skip')
        self.buttons['clear'] = Button(plt.axes([0.20, 0.02, 0.12, 0.05]), '🧹 Clear')  
        self.buttons['save'] = Button(plt.axes([0.35, 0.02, 0.12, 0.05]), '💾 Save & Next')
        
        # Brush size buttons
        self.buttons['small'] = Button(plt.axes([0.70, 0.02, 0.08, 0.05]), 'Small (10)')
        self.buttons['medium'] = Button(plt.axes([0.80, 0.02, 0.08, 0.05]), 'Medium (20)')
        self.buttons['large'] = Button(plt.axes([0.90, 0.02, 0.08, 0.05]), 'Large (40)')
        
        # Connect button events
        self.buttons['skip'].on_clicked(self._skip)
        self.buttons['clear'].on_clicked(self._clear)
        self.buttons['save'].on_clicked(self._save)
        self.buttons['small'].on_clicked(lambda x: self._set_brush(10))
        self.buttons['medium'].on_clicked(lambda x: self._set_brush(20))
        self.buttons['large'].on_clicked(lambda x: self._set_brush(40))
        
        # Instructions
        instructions = [
            "KEYBOARD SHORTCUTS (also work if buttons fail):",
            "S = Save and continue",
            "K = Skip this image",  
            "C = Clear mask",
            "1 = Small brush (10px)",
            "2 = Medium brush (20px)",
            "3 = Large brush (40px)",
            " ",
            "MOUSE:",
            "• LEFT CLICK + DRAG = Draw clouds",
            "• RIGHT CLICK + DRAG = Erase"
        ]
        
        for i, line in enumerate(instructions):
            y_pos = 0.88 - (i * 0.03)
            weight = 'bold' if i == 0 else 'normal'
            self.fig.text(0.02, y_pos, line,
                         transform=self.fig.transFigure,
                         fontsize=9,
                         weight=weight,
                         color='#2c3e50')
        
        # Connect mouse events
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('motion_notify_event', self._on_motion)
        self.fig.canvas.mpl_connect('button_release_event', self._on_release)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
        
        # Connect close event
        self.fig.canvas.mpl_connect('close_event', self._on_close)
        
        plt.tight_layout(rect=[0, 0.1, 1, 0.95])
    
    def _on_click(self, event):
        """Handle mouse click"""
        if event.inaxes != self.ax:
            return
        
        self.drawing = True
        self._draw_at(event.xdata, event.ydata, event.button)
    
    def _on_motion(self, event):
        """Handle mouse motion"""
        if not self.drawing or event.inaxes != self.ax:
            return
        self._draw_at(event.xdata, event.ydata, event.button)
    
    def _on_release(self, event):
        """Handle mouse release"""
        self.drawing = False
    
    def _on_key(self, event):
        """Handle keyboard shortcuts"""
        key = event.key.lower()
        
        if key == 's':
            self._save(event)
        elif key == 'k':
            self._skip(event)
        elif key == 'c':
            self._clear(event)
        elif key == '1':
            self._set_brush(10)
        elif key == '2':
            self._set_brush(20)
        elif key == '3':
            self._set_brush(40)
    
    def _on_close(self, event):
        """Handle window close"""
        if self.result is None:
            self.result = "skipped"  # Assume skip if closed without saving
    
    def _draw_at(self, x, y, button):
        """Draw at coordinates"""
        if x is None or y is None:
            return
        
        x, y = int(x), int(y)
        
        if button == 1:  # Left button = draw
            cv2.circle(self.mask, (x, y), self.brush_size, 255, -1)
        elif button == 3:  # Right button = erase
            cv2.circle(self.mask, (x, y), self.brush_size, 0, -1)
        else:
            return
        
        # Update display
        self._update_display()
    
    def _update_display(self):
        """Update the display with current mask"""
        self.ax.clear()
        
        # Create overlay
        overlay = self.image.copy()
        mask_resized = cv2.resize(self.mask, 
                                 (self.image.shape[1], self.image.shape[0]))
        
        # Red overlay for clouds
        overlay[mask_resized > 0] = [255, 0, 0]
        blended = cv2.addWeighted(overlay, 0.3, self.image, 0.7, 0)
        
        self.ax.imshow(blended)
        
        # Check if mask already exists
        mask_path = self.image_path.with_name(self.image_path.stem + '_mask.png')
        existing_text = " (mask exists)" if mask_path.exists() else ""
        
        self.ax.set_title(f"Cloud pixels: {np.sum(self.mask > 0):,} | Brush: {self.brush_size}px{existing_text}")
        self.ax.axis('off')
        
        self.fig.canvas.draw_idle()
    
    def _set_brush(self, size):
        """Set brush size"""
        self.brush_size = size
        print(f"   Brush: {size}px")
        self._update_display()
    
    def _clear(self, event):
        """Clear the mask"""
        self.mask.fill(0)
        self._update_display()
        print("   🧹 Mask cleared")
    
    def _skip(self, event):
        """Skip this image"""
        self.result = "skipped"
        print(f"   ⏭️ Skipping {self.image_path.name}")
        plt.close(self.fig)
    
    def _save(self, event):
        """Save mask"""
        # Create mask path
        mask_path = self.image_path.with_name(self.image_path.stem + '_mask.png')
        
        # Check if mask already exists
        if mask_path.exists():
            overwrite = input(f"   Mask already exists for {self.image_path.name}. Overwrite? (y/n): ").strip().lower()
            if overwrite != 'y':
                print("   Skipped - keeping existing mask")
                self.result = "skipped"
                plt.close(self.fig)
                return
        
        # Resize mask to original image size if needed
        import rasterio
        with rasterio.open(self.image_path) as src:
            orig_h, orig_w = src.height, src.width
        
        # Resize mask to original dimensions
        mask_fullsize = cv2.resize(self.mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        
        cv2.imwrite(str(mask_path), mask_fullsize)
        self.result = "saved"
        print(f"   💾 Saved mask for {self.image_path.name}")
        plt.close(self.fig)
    
    def run(self, image_path, idx, total):
        """Run labeling for one image"""
        print(f"\n[{idx}/{total}] {image_path.name}")
        
        # Load image
        if not self.load_image(image_path):
            return None
        
        # Check if mask already exists and ask if user wants to skip
        mask_path = image_path.with_name(image_path.stem + '_mask.png')
        if mask_path.exists():
            print(f"   ⚡ Mask already exists for this image")
            skip = input("   Skip this image? (y/n): ").strip().lower()
            if skip == 'y':
                print("   Skipping - using existing mask")
                return str(mask_path)
        
        # Create interface
        self.create_interface()
        
        # Show and wait
        plt.show(block=True)
        
        # Return result
        if self.result == "saved":
            return str(image_path.with_name(image_path.stem + '_mask.png'))
        return None

def smart_labeling():
    """Smart labeling that handles skips and finds replacements"""
    data_path = Path("../data/planet_images")
    
    print("🎯 SMART LABELING WITH DUPLICATE PREVENTION")
    print("="*60)
    print("Features:")
    print("• Loads existing masks when available")
    print("• Prevents re-labeling the same image")
    print("• Asks before overwriting existing masks")
    print("="*60)
    
    # Load existing labels if they exist
    labels = {}
    if Path('working_labels.json').exists():
        with open('working_labels.json', 'r') as f:
            labels = json.load(f)
        print(f"📂 Loaded {len(labels)} existing labels from working_labels.json")
    
    # Target counts
    target_per_location = 50  # Increased for better training
    max_attempts_per_location = 100
    
    # Track progress
    attempts = {loc: 0 for loc in LOCATION_INFO.keys()}
    successes = {loc: 0 for loc in LOCATION_INFO.keys()}
    all_images = {}
    
    # First, collect all images
    for location in LOCATION_INFO.keys():
        loc_path = data_path / location
        if loc_path.exists():
            files = list(loc_path.rglob("*.tif")) + list(loc_path.rglob("*.tiff"))
            # Sort by name for consistency
            files.sort()
            all_images[location] = files
            print(f"📍 {location}: {len(files)} images found")
        else:
            all_images[location] = []
            print(f"⚠️  {location}: No folder found")
    
    # Count already labeled images
    for img_path_str in labels.keys():
        img_path = Path(img_path_str)
        for location in LOCATION_INFO.keys():
            if location in str(img_path):
                successes[location] += 1
                break
    
    print(f"\n🎯 Goal: {target_per_location} images from each location")
    print(f"📊 Already labeled:")
    for location in LOCATION_INFO.keys():
        name = LOCATION_INFO[location]["name"].split('(')[0].strip()
        print(f"   {name:10}: {successes[location]:2}/{target_per_location}")
    
    print("="*60)
    
    # Create labeler instance
    labeler = WorkingLabeler()
    
    # Label until we have enough from each location
    while min(successes.values()) < target_per_location:
        for location in LOCATION_INFO.keys():
            if successes[location] >= target_per_location:
                continue
            
            if attempts[location] >= max_attempts_per_location:
                print(f"⚠️  Max attempts reached for {location}")
                continue
            
            if not all_images[location]:
                print(f"❌ No images available for {location}")
                continue
            
            # Try the next image
            while attempts[location] < len(all_images[location]):
                img_path = all_images[location][attempts[location]]
                attempts[location] += 1
                
                # Skip if already labeled
                if str(img_path) in labels:
                    continue
                
                print(f"\n📍 {LOCATION_INFO[location]['name'].split('(')[0].strip()}")
                print(f"   Attempt {attempts[location]}/{len(all_images[location])}")
                print(f"   Progress: {successes[location]}/{target_per_location}")
                
                # Run labeling
                mask_path = labeler.run(img_path, sum(attempts.values()), 100)
                
                if mask_path:
                    labels[str(img_path)] = mask_path
                    successes[location] += 1
                    print(f"   ✅ SUCCESS! {successes[location]}/{target_per_location}")
                    
                    # Save progress after each successful label
                    with open('working_labels.json', 'w') as f:
                        json.dump(labels, f, indent=2)
                    print(f"   💾 Saved progress to working_labels.json")
                    
                    # Update display
                    print(f"\n📊 PROGRESS:")
                    for loc in LOCATION_INFO.keys():
                        name = LOCATION_INFO[loc]["name"].split('(')[0].strip()
                        print(f"   {name:10}: {successes[loc]:2}/{target_per_location}")
                    print("-" * 40)
                    
                    break  # Move to next location
                else:
                    print(f"   ⏭️ Skipped")
                    
                    # If we've tried too many, move on
                    if attempts[location] - successes[location] > 30:
                        print(f"⚠️  Too many skips for {location}, moving on")
                        break
        
        # Check if we're stuck
        if all(successes[loc] >= target_per_location or 
               attempts[loc] >= max_attempts_per_location 
               for loc in LOCATION_INFO.keys()):
            break
    
    # Final results
    print("\n" + "="*60)
    print("🎉 LABELING COMPLETE!")
    print("="*60)
    
    total_labeled = sum(successes.values())
    print(f"📊 TOTAL LABELED: {total_labeled} images")
    
    for location in LOCATION_INFO.keys():
        name = LOCATION_INFO[location]["name"].split('(')[0].strip()
        print(f"📍 {name:10}: {successes[location]:2} images")
    
    if labels:
        # Save final labels
        with open('working_labels.json', 'w') as f:
            json.dump(labels, f, indent=2)
        
        print(f"\n📁 Labels saved to: working_labels.json")
        
        # Create splits
        items = list(labels.items())
        random.shuffle(items)
        split_idx = int(len(items) * 0.8)
        
        splits = {
            "train": dict(items[:split_idx]),
            "val": dict(items[split_idx:]),
            "stats": {
                "total": len(items),
                "train": len(items[:split_idx]),
                "val": len(items[split_idx:]),
                "by_location": {loc: successes[loc] for loc in LOCATION_INFO.keys()}
            }
        }
        
        with open('working_splits.json', 'w') as f:
            json.dump(splits, f, indent=2)
        
        print(f"📊 Created train/val split")
        print(f"   Training: {splits['stats']['train']} images")
        print(f"   Validation: {splits['stats']['val']} images")
        
        print(f"\n🎯 READY TO TRAIN!")
        print(f"   Run: python train.py")
        
        # Quick stats
        print(f"\n💡 TIPS FOR TRAINING:")
        print(f"   1. You have {total_labeled} labeled images")
        print(f"   2. GPU will accelerate training significantly")
        print(f"   3. After training, run: python filter.py ../data/planet_images")
    
    else:
        print("\n❌ No images were labeled!")

if __name__ == "__main__":
    smart_labeling()