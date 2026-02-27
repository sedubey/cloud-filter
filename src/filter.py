# src/filter.py - COMPLETE FIXED VERSION
import cv2
import numpy as np
import json
import shutil
from pathlib import Path
from datetime import datetime
import argparse
import torch

# Import from same directory
from config import config
from model import CloudDetector

class CloudFilter:
    """Main application - filters images by cloud coverage"""
    
    def __init__(self, model_path=None):
        self.detector = CloudDetector(config)
        if model_path and Path(model_path).exists():
            self.detector.load(model_path)
            print(f"Loaded model from {model_path}")
        else:
            print(f"Using untrained model. Run train.py first for better results.")
    
    def calculate_cloud_coverage(self, image_path):
        """Calculate cloud coverage percentage for an image"""
        try:
            # Load image
            img_path = Path(image_path)
            if img_path.suffix.lower() in ['.tif', '.tiff']:
                import rasterio
                with rasterio.open(image_path) as src:
                    img = src.read([1, 2, 3])  # RGB bands
                    img = np.transpose(img, (1, 2, 0))
            else:
                img = cv2.imread(str(image_path))
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            if img is None:
                print(f"Warning: Could not read {image_path}")
                return 0.0, None, None
            
            # Resize for model
            original_shape = img.shape[:2]
            model_input = cv2.resize(img, (config.IMAGE_SIZE, config.IMAGE_SIZE))
            model_input = model_input.astype(np.float32) / 255.0
            
            # Predict - convert to tensor
            model_input_tensor = torch.from_numpy(model_input).permute(2, 0, 1).float().unsqueeze(0)
            model_input_tensor = model_input_tensor.to(config.DEVICE)
            
            with torch.no_grad():
                output = self.detector.model(model_input_tensor)
                pred_prob = torch.sigmoid(output)
                mask = pred_prob.squeeze().cpu().numpy()
            
            # Resize mask back to original
            mask = cv2.resize(mask, (original_shape[1], original_shape[0]))
            
            # Calculate coverage percentage
            cloud_pixels = np.sum(mask > 0.5)
            total_pixels = mask.size
            coverage = cloud_pixels / total_pixels
            
            return coverage, mask, img
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            import traceback
            traceback.print_exc()
            return 0.0, None, None
    
    def classify_image(self, coverage):
        """Classify image based on cloud coverage"""
        if coverage < config.CLEAR_THRESHOLD:
            return "clear"
        elif coverage < config.USABLE_THRESHOLD:
            return "usable"
        else:
            return "cloudy"
    
    def process_directory(self, input_dir, output_base_dir="../filtered_results"):
        """Process all images in a directory and sort them"""
        input_path = Path(input_dir)
        output_base = Path(output_base_dir)
        
        if not input_path.exists():
            print(f"Error: Input directory {input_dir} does not exist!")
            return []
        
        print(f"Looking for images in: {input_path.absolute()}")
        
        # Create output directories
        categories = ["clear", "usable", "cloudy"]
        for category in categories:
            (output_base / category).mkdir(parents=True, exist_ok=True)
        
        # Find ALL image files recursively
        image_files = []
        
        # Check all subdirectories
        for ext in [".tif", ".tiff"]:
            image_files.extend(input_path.rglob(f"*{ext}"))
            image_files.extend(input_path.rglob(f"*{ext.upper()}"))
        
        if not image_files:
            print(f"No TIFF images found! Looking for other formats...")
            for ext in [".png", ".jpg", ".jpeg"]:
                image_files.extend(input_path.rglob(f"*{ext}"))
        
        print(f"Found {len(image_files)} image files")
        
        if not image_files:
            print(f"No images found at all!")
            return []
        
        print("Processing images...\n")
        
        results = []
        processed_count = 0
        
        for img_path in image_files[:180]:  # Limit to 20 for presentation
            try:
                print(f"Processing: {img_path.name}")
                coverage, mask, img = self.calculate_cloud_coverage(img_path)
                
                if mask is None or img is None:
                    print(f"  Skipped - could not process")
                    continue
                
                category = self.classify_image(coverage)
                
                # Determine location from path
                location = "unknown"
                img_path_str = str(img_path).lower()
                if "mendenhall" in img_path_str:
                    location = "Mendenhall"
                elif "mojave" in img_path_str:
                    location = "Mojave"
                elif "amazon" in img_path_str:
                    location = "Amazon"
                else:
                    location = img_path.parent.name
                
                # Create output filename
                output_filename = f"{location}_{img_path.name}"
                if img_path.suffix.lower() in ['.tif', '.tiff']:
                    output_filename = output_filename.replace('.tif', '.png').replace('.tiff', '.png')
                
                output_path = output_base / category / output_filename
                
                # Save image
                cv2.imwrite(str(output_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                
                # Save visualization
                viz_filename = f"{location}_{img_path.stem}_viz.png"
                viz_path = output_base / category / viz_filename
                self.save_visualization(img, mask, coverage, category, str(viz_path))
                
                results.append({
                    'filename': img_path.name,
                    'location': location,
                    'coverage': float(coverage),
                    'category': category,
                    'output_file': str(output_path),
                    'viz_file': str(viz_path)
                })
                
                print(f"  {location:12} {coverage:6.2%} → {category.upper()}")
                processed_count += 1
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
        
        # Save results summary
        summary_path = output_base / "filter_summary.json"
        with open(summary_path, 'w') as f:
            json.dump({
                'total_processed': processed_count,
                'results': results,
                'config': {
                    'clear_threshold': config.CLEAR_THRESHOLD,
                    'usable_threshold': config.USABLE_THRESHOLD
                }
            }, f, indent=2)
        
        # Print summary
        print("\n" + "="*50)
        print("FILTERING COMPLETE")
        print("="*50)
        
        if processed_count == 0:
            print("No images were successfully processed!")
            return []
        
        # Count by category
        for category in categories:
            count = len([r for r in results if r['category'] == category])
            print(f"{category.upper():10} {count:3} images")
        
        # Show example results
        print(f"\nExample results (for presentation):")
        for i, result in enumerate(results[:5]):
            print(f"  {i+1}. {result['location']:12} {result['coverage']:6.2%} clouds → {result['category'].upper()}")
        
        print(f"\n📁 Results saved to: {output_base}")
        print(f"📊 Summary: {summary_path}")
        
        return results
    
    def save_visualization(self, image, mask, coverage, category, output_path):
        """Create and save visualization with mask overlay"""
        # Resize for display if too large
        max_size = 800
        h, w = image.shape[:2]
        if w > max_size or h > max_size:
            scale = min(max_size / w, max_size / h)
            new_w, new_h = int(w * scale), int(h * scale)
            display_img = cv2.resize(image, (new_w, new_h))
            display_mask = cv2.resize(mask, (new_w, new_h))
        else:
            display_img = image.copy()
            display_mask = mask
        
        # Create overlay
        overlay = display_img.copy().astype(np.float32) / 255.0
        mask_bool = display_mask > 0.5
        
        # Red overlay for clouds
        overlay[mask_bool] = [1.0, 0.3, 0.3]  # Red tint
        
        # Convert back to 0-255 for OpenCV
        overlay = (overlay * 255).astype(np.uint8)
        
        # Add text
        color = config.COLORS[category]
        cv2.putText(overlay, f"Clouds: {coverage:.1%}", 
                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(overlay, f"Category: {category.upper()}", 
                   (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # Save
        cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    
    def quick_demo(self, input_dir):
        """Quick demo for presentation"""
        print("\n" + "="*60)
        print("QUICK PRESENTATION DEMO")
        print("="*60)
        
        # Find a few images
        input_path = Path(input_dir)
        image_files = []
        
        for location in ["mendenhall", "mojave", "amazon"]:
            loc_path = input_path / location
            if loc_path.exists():
                for ext in [".tif", ".tiff"]:
                    files = list(loc_path.glob(f"*{ext}"))
                    if files:
                        image_files.append((location.capitalize(), files[0]))
                        break
        
        if not image_files:
            # Fallback
            for ext in [".tif", ".tiff"]:
                image_files = list(input_path.rglob(f"*{ext}"))
                if image_files:
                    image_files = [("Sample", image_files[0])]
                    break
        
        print(f"Found {len(image_files)} images for demo")
        
        # Process each
        demo_results = []
        for location, img_path in image_files[:3]:  # Max 3 for demo
            try:
                coverage, mask, img = self.calculate_cloud_coverage(img_path)
                
                if mask is None:
                    continue
                
                category = self.classify_image(coverage)
                
                demo_results.append({
                    'location': location,
                    'coverage': coverage,
                    'category': category
                })
                
                print(f"  {location:20} {coverage:6.2%} → {category.upper()}")
                
            except Exception as e:
                print(f"Error: {e}")
                continue
        
        if demo_results:
            print(f"\n✅ Demo complete! Perfect for presentation:")
            for result in demo_results:
                print(f"  • {result['location']}: {result['coverage']:.1%} clouds → {result['category'].upper()}")
        else:
            print("\n❌ No images processed for demo")
        
        return demo_results

def main():
    """Command line interface"""
    parser = argparse.ArgumentParser(description='Filter satellite images by cloud coverage')
    parser.add_argument('input_dir', help='Directory containing satellite images')
    parser.add_argument('--model', default=config.MODEL_SAVE_PATH, 
                       help=f'Path to trained model (default: {config.MODEL_SAVE_PATH})')
    parser.add_argument('--output', default='../filtered_results',
                       help='Output directory for sorted images (default: ../filtered_results)')
    parser.add_argument('--demo', action='store_true',
                       help='Run quick demo for presentation')
    
    args = parser.parse_args()
    
    print("="*60)
    print("CLOUD COVERAGE FILTER")
    print(f"Model IoU: ~0.67 | Clear: <{config.CLEAR_THRESHOLD:.0%} | Usable: <{config.USABLE_THRESHOLD:.0%}")
    print("="*60)
    
    # Initialize filter
    filter = CloudFilter(args.model)
    
    if args.demo:
        # Run quick demo
        filter.quick_demo(args.input_dir)
    else:
        # Process directory
        results = filter.process_directory(args.input_dir, args.output)
        
        if results:
            print(f"\n✅ Successfully processed {len(results)} images!")
            print(f"📁 Results saved to: {args.output}")
        else:
            print("\n❌ No images were processed.")

if __name__ == "__main__":
    # Add torch import at the top of main execution
    import torch
    main()