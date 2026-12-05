import os
import glob
import json
import cv2

def run_face_detection(input_dir='images', output_dir='outputs', config_file='best_face_detector_config.json'):
    # Check for configuration file
    if not os.path.exists(config_file):
        print(f"Error: Configuration file {config_file} not found. Running with defaults.")
        scale_factor = 1.1
        min_neighbors = 5
        min_size = (30, 30)
    else:
        with open(config_file, 'r') as f:
            loaded_params = json.load(f)
        scale_factor = loaded_params.get('scaleFactor', 1.1)
        min_neighbors = loaded_params.get('minNeighbors', 5)
        min_size = tuple(loaded_params.get('minSize', [30, 30]))
        print(f"Loaded configurations: scaleFactor={scale_factor}, minNeighbors={min_neighbors}, minSize={min_size}")

    # Load OpenCV Cascade Classifier
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar Cascade model XML.")

    # Find images
    supported_extensions = ['*.jpg', '*.jpeg', '*.png', '*.webp']
    image_files = []
    for ext in supported_extensions:
        image_files.extend(glob.glob(os.path.join(input_dir, ext)))
        image_files.extend(glob.glob(os.path.join(input_dir, ext.upper())))

    if not image_files:
        print(f"No images found in '{input_dir}' directory.")
        return

    os.makedirs(output_dir, exist_ok=True)
    print(f"Found {len(image_files)} images to process.
")

    for img_path in image_files:
        image = cv2.imread(img_path)
        if image is None:
            print(f"Warning: Could not read {img_path}. Skipping.")
            continue
            
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size
        )
        
        # Draw bounding boxes
        for (x, y, w, h) in faces:
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 3)
            
        # Save file
        filename = os.path.basename(img_path)
        output_path = os.path.join(output_dir, filename)
        cv2.imwrite(output_path, image)
        print(f"Processed {filename}: Detected {len(faces)} faces -> Saved to {output_path}")

if __name__ == '__main__':
    run_face_detection()
