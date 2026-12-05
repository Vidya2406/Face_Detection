Automated Face Detection Project
This project provides an automated tool to run batch face detection across a folder of images using OpenCV's Haar Cascade classifier, dynamically configured via saved parameters.

Project Layout
├── face_detection.py             # Main execution script
├── best_face_detector_config.json # Hyperparameter configs
├── requirements.txt              # Project dependencies
├── .gitignore                    # Version control exclusions
├── images/                       # Place raw input images here
└── outputs/                      # Processed images saved here
Quick Start
Install dependencies:

pip install -r requirements.txt
Run detection: Place any images you want to analyze in the images/ directory, then run the automation script:

python face_detection.py
View results: Your annotated outputs with green bounding boxes will be rendered in the outputs/ folder.
