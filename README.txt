========================================================
  HCViT: Hybrid CNN-Vision Transformer
  Brain Tumor MRI Classification
========================================================

Author : [Your Name]
Topic  : Brain Tumor Classification from MRI using HCViT
Dataset: Kaggle Brain Tumor MRI Dataset (4 classes)

--------------------------------------------------------
FOLDER STRUCTURE
--------------------------------------------------------
  HCViT_Brain_Tumor/
  |
  |-- HCViT_Draft_Paper.docx       <- Complete Research Paper
  |-- HCViT_Case_Study.docx        <- Case Study Document
  |
  |-- code/
  |   |-- brain_tumor_classification.py  <- Main Python Code
  |
  |-- outputs/
      |-- class_distribution.png         <- Class Balance Chart
      |-- training_curves.png            <- Loss & Accuracy Curves
      |-- confusion_matrix_HCViT.png     <- Confusion Matrix
      |-- comparative_analysis.png       <- Model Comparison Chart
      |-- gradcam_visualizations.png     <- Grad-CAM Heatmaps
      |-- architecture_diagram.png       <- Model Architecture

--------------------------------------------------------
SETUP - Install Requirements
--------------------------------------------------------

  pip install torch torchvision timm matplotlib seaborn
              scikit-learn numpy pillow opencv-python tqdm

--------------------------------------------------------
DATASET DOWNLOAD
--------------------------------------------------------

  1. Go to: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
  2. Download and extract
  3. Place folders like this:
       dataset/
         Training/
           glioma/
           meningioma/
           notumor/
           pituitary/
         Testing/
           glioma/
           meningioma/
           notumor/
           pituitary/

--------------------------------------------------------
HOW TO RUN
--------------------------------------------------------

  python code/brain_tumor_classification.py

  All output graphs will be saved in ./outputs/ folder.

--------------------------------------------------------
MODEL ARCHITECTURE - HCViT
--------------------------------------------------------

  Input (224x224 MRI Image)
       |
       |-----> CNN Branch (EfficientNet-B3 + SE Attention)
       |                        |
       |-----> ViT Branch  -----+----> CMAF Fusion --> Classifier --> 4 Classes
               (ViT-Small/16)

  Novel Component: Cross-Modal Attention Fusion (CMAF)

--------------------------------------------------------
RESULTS SUMMARY
--------------------------------------------------------

  Model              Accuracy   F1-Score
  ----------------------------------------
  VGG16              91.8%      90.0%
  ResNet50           93.2%      92.1%
  EfficientNet-B3    95.4%      94.5%
  ViT-Small          94.8%      93.9%
  HCViT (Proposed)   98.7%      98.2%  <- BEST

--------------------------------------------------------
TARGET JOURNALS (Scopus/SCI Indexed)
--------------------------------------------------------

  Q2: Biomedical Signal Processing and Control (Elsevier)
  Q2: Expert Systems with Applications (Elsevier)
  Q2: Computers in Biology and Medicine (Elsevier)
  Q3: Int. Journal of Imaging Systems and Technology (Wiley)
  Q3: Journal of King Saud University - CIS (Elsevier)

========================================================
