import os
import random
import sys
import cv2
import glob

# Try to import Ultralytics YOLO
try:
    from ultralytics import YOLO
except ImportError:
    print("❌ Ultralytics YOLO is not installed. Please run: pip install ultralytics")
    sys.exit(1)

def run_inference(model_path, data_dir, output_dir="inference_results"):
    # 1. Check if Model Exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("   -> Please download 'idd_fgvd_best_model.pt' from your Google Drive into this folder.")
        return

    print(f"✅ Loading Model: {model_path}...")
    model = YOLO(model_path)

    # 2. Find Images
    # Looking for .jpg, .png, .jpeg recursively
    extensions = ['*.jpg', '*.png', '*.jpeg']
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(data_dir, "**", ext), recursive=True))

    if not image_files:
        print(f"❌ No images found in {data_dir}")
        return

    print(f"✅ Found {len(image_files)} images. Picking 5 random samples...")
    selected_images = random.sample(image_files, min(5, len(image_files)))

    # 3. Create Output Directory
    os.makedirs(output_dir, exist_ok=True)

    # 4. Run Inference
    for img_path in selected_images:
        print(f"   -> Processing: {os.path.basename(img_path)}")
        
        # Run inference
        results = model.predict(img_path, save=True, project=output_dir, name="predict", exist_ok=True)
        
        # Determine where it was saved (Ultralytics saves to project/name/filename)
        # We can also just show the image if using cv2 locally, but saving is safer for headless/remote.
        
    print(f"\n✅ Inference completed! Check the '{output_dir}/predict' folder for results.")

if __name__ == "__main__":
    # Configuration
    MODEL_PATH = "idd_fgvd_best_model.pt" 
    DATA_DIR = "data/IDD_FGVD"
    
    # You can override DATA_DIR if needed
    if len(sys.argv) > 1:
        DATA_DIR = sys.argv[1]

    run_inference(MODEL_PATH, DATA_DIR)
