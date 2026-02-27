# cloud-filter
=======
🌤️ Cloud Detection & Filtering for Satellite Imagery
A complete pipeline for detecting and filtering clouds in satellite images using deep learning. This project helps researchers and analysts automatically classify satellite imagery by cloud coverage.

📋 Project Overview
This system processes satellite images from Planet Labs, detects clouds using a U-Net neural network, and categorizes images based on cloud coverage:

Clear: <20% cloud coverage (optimal for analysis)

Usable: 20-50% cloud coverage (partial cloud cover)

Cloudy: >50% cloud coverage (limited usability)

🚀 Quick Start
1. Install Dependencies
bash
# Install Python packages
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# Or install manually:
pip install numpy opencv-python matplotlib rasterio tqdm scikit-learn
2. Download Satellite Images
bash
# Run the download manager
python DownloadManager.py

# Choose option 1 to download Summer 2023 for all locations
# Wait for orders to complete on Planet dashboard
3. Label Images for Training
bash
# Launch the labeling interface
python quick_label.py

# Label clouds in images:
# • Left-click + drag to mark clouds
# • Right-click + drag to erase
# • S = Save, K = Skip, C = Clear
# • Aim for 50+ images from each location
4. Train the Model
bash
# Train the cloud detection model (uses GPU if available)
python train.py

# Training includes:
# • Automatic validation
# • Early stopping
# • Mixed precision training
# • Model checkpointing
5. Filter Images by Cloud Coverage
bash
# Process a directory of satellite images
python filter.py ../data/planet_images

# Or run a quick demo:
python filter.py ../data/planet_images --demo
📁 Project Structure
text
cloud-detection/
├── src/
│   ├── config.py           # Configuration settings
│   ├── model.py           # U-Net model definition
│   ├── train.py           # Training script
│   ├── filter.py          # Cloud filtering application
│   └── quick_label.py     # Image labeling interface
├── DownloadManager.py     # Planet Labs download manager
├── AutoDownload.py       # Planet API integration
├── data/
│   └── planet_images/    # Downloaded satellite images
│       ├── mendenhall/   # Alaska glacier images
│       ├── mojave/       # Desert images
│       └── amazon/       # Rainforest images
├── trained_models/       # Saved model checkpoints
├── filtered_results/     # Categorized output images
├── working_labels.json   # Manual labels for training
└── requirements.txt      # Python dependencies
🔧 Configuration
Key parameters in config.py:

python
CLEAR_THRESHOLD = 0.20      # <20% cloud coverage = Clear
USABLE_THRESHOLD = 0.50     # <50% cloud coverage = Usable
IMAGE_SIZE = 256           # Input size for model
BATCH_SIZE = 8             # Training batch size
LEARNING_RATE = 0.001      # Learning rate
📊 Model Performance
The U-Net model achieves:

IoU Score: ~0.67-0.85 (Intersection over Union)

Inference Time: ~0.1 seconds per image on GPU

Accuracy: >90% on validation set

🌍 Supported Locations
Location	Characteristics	Special Considerations
Mendenhall Glacier (Alaska)	Snow/ice terrain	White snow can be confused with clouds
Mojave Desert (California)	Sand/rock terrain	Sand can appear cloud-like
Amazon Rainforest (Brazil)	Dense vegetation	Clouds are white against green backdrop
🎯 Use Cases
Research: Filter cloudy images for environmental monitoring

Agriculture: Get clear images for crop analysis

Disaster Response: Quickly assess post-disaster imagery

Climate Studies: Analyze glacier retreat with cloud-free images

💡 Tips for Best Results
Labeling
Label at least 50 images from each location

Be conservative - only label obvious clouds

Use larger brush for thin/transparent clouds

Save often to avoid losing work

Training
Use GPU for faster training (RTX 5060 recommended)

Monitor validation IoU - aim for >0.85

Let early stopping prevent overfitting

Save best model automatically

Filtering
Process in batches of ~100 images

Check visualizations for model errors

Adjust thresholds in config.py if needed

Save summaries for analysis

🔄 Workflow Summary
text
1. Download → 2. Label → 3. Train → 4. Filter → 5. Analyze
    ↓           ↓          ↓          ↓           ↓
 Planet API   Manual    GPU/CPU    Automatic   Results
 Images      Labels    Training   Sorting     JSON/PNG
📈 Output Results
The filter creates:

text
filtered_results/
├── clear/           # <20% clouds
├── usable/          # 20-50% clouds  
├── cloudy/          # >50% clouds
└── filter_summary.json  # Complete statistics
Each image includes:

Original image (converted to PNG)

Visualization with cloud overlay

Cloud coverage percentage

Classification category

🛠️ Technical Details
Model Architecture
Backbone: U-Net with residual connections

Input: 256×256 RGB images

Output: Binary cloud mask

Loss: Dice Loss + BCE Loss

Optimizer: AdamW with cosine annealing

Data Augmentation
Random flips (horizontal/vertical)

Random rotation (0°, 90°, 180°, 270°)

Brightness/contrast adjustments

Probability: 70% per augmentation

Performance Optimizations
Mixed precision training (FP16/FP32)

Gradient clipping for stability

Early stopping to prevent overfitting

Automatic checkpointing

🔍 Troubleshooting
Common Issues & Solutions
"No images found"

Check data/planet_images/ directory

Ensure .tif files exist

Run DownloadManager first

"CUDA out of memory"

Reduce BATCH_SIZE in config.py

Use smaller IMAGE_SIZE

Close other GPU applications

"Model not learning"

Label more diverse images

Check class imbalance

Adjust learning rate

"Poor cloud detection"

Add more training examples

Label edge cases (thin clouds)

Retrain with different augmentation

📚 Citation
If you use this code in your research, please cite:

text
Cloud Detection Pipeline for Satellite Imagery, 2024
U-Net based segmentation for Planet Labs data
🤝 Contributing
Contributions welcome! Please:

Fork the repository

Create a feature branch

Add tests for new features

Submit a pull request

📄 License
MIT License - see LICENSE file for details

📧 Contact
For questions or support, please open an issue on GitHub.

Next Steps:

Run python DownloadManager.py to get data

Label 50+ images with python quick_label.py

Train with python train.py

Filter images with python filter.py ../data/planet_images

Happy cloud hunting! 🌤️
