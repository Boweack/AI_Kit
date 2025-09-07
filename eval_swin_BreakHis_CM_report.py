import torch
import torch.nn as nn
import timm
import pandas as pd
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

#Configure GPU/CPU
PROCESSER = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#Set file paths
MAGNIFICATION = 400  #Must match training magnification
MODEL_PATH = f"C:/Users/bowes/Downloads/AI_Kit_Code/models/swin_BreakHis_{MAGNIFICATION}X_trained.pth"
TEST_CSV = "C:/Users/bowes/Downloads/AI_Kit_Code/data/BreakHis_split/test.csv"
ORIGINAL_IMAGES = "C:/Users/bowes/Downloads/AI_Kit_Code/data/BreaKHiis/BreaKHis_v1/"
MODEL_RESULTS = "C:/Users/bowes/Downloads/AI_Kit_Code/results/"

#Configure model
MODEL_CLASSES = 2
MODEL_TYPE = 'swin_base_patch4_window7_224'

#Set BreakHis class names
CLASS_NAMES = [
    'Benign', 
    'Malignant'
]

#Load model from model path
def load_model(model_path, model_type, model_classes):
    model = timm.create_model(model_type, num_classes=model_classes, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=PROCESSER))
    model = model.to(PROCESSER)
    model.eval()
    return model

#Load testing data with preprocessing to convert to readable format and normalize values
def load_image(row, base_dir):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    filepath = row['filename']
    label = row['label']
    
    #Handle path format
    if os.path.isabs(filepath) or filepath.startswith('BreaKHis_v1'):
        img_path = os.path.join(base_dir, filepath) if not os.path.isabs(filepath) else filepath
    else:
        filename = os.path.basename(filepath)
        mag_folder = f"{row['mag']}X"
        grp_folder = row['grp']
        img_path = os.path.join(base_dir, mag_folder, grp_folder, filename)
    
    img = Image.open(img_path).convert('RGB')
    return transform(img), label

#Load testing data filtered by magnification
def load_test_data(csv_file, img_dir):
    data = pd.read_csv(csv_file)
    data = data[data['mag'] == MAGNIFICATION]
    test_images = []
    test_labels = []
    
    for idx, row in data.iterrows():
        image, label = load_image(row, img_dir)
        test_images.append(image)
        test_labels.append(label)
    
    dataset = list(zip(test_images, test_labels))
    test_loader = DataLoader(dataset, batch_size=16, shuffle=False)
    return test_loader

#Generate predictions on testing data
def get_predictions(model, test_loader):
    all_predictions = []
    all_probabilities = []
    all_labels = []
    
    #Feed forward with no backpropigation
    with torch.no_grad():
        for images, labels in test_loader:
            if isinstance(images, list):
                images = torch.stack(images)
            
            images = images.to(PROCESSER)
            labels = torch.tensor(labels).to(PROCESSER)
            
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            _, predictions = torch.max(outputs, 1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return np.array(all_labels), np.array(all_predictions), np.array(all_probabilities)

#Create and save confusion matrix for results
def plot_confusion_matrix(true_labels, predictions, class_names):
    cm = confusion_matrix(true_labels, predictions)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    
    plt.title(f'Confusion Matrix - Swin Transformer BreakHis {MAGNIFICATION}X')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    
    #Save CM to model reulst directory
    os.makedirs(MODEL_RESULTS, exist_ok=True)
    plt.savefig(os.path.join(MODEL_RESULTS, f'confusion_matrix_swin_BreakHis_{MAGNIFICATION}X.png'), 
                dpi=300, bbox_inches='tight')
    plt.show()
    return cm

#Print evaluation metrics
#def print_metrics(true_labels, predictions, class_names):
#    #Sklearn net class accuracy
#    accuracy = accuracy_score(true_labels, predictions)
#    print(f"\nOverall Accuracy: {accuracy:.4f}")
#
#    #Sklearn classification report
#    print("\nClassification Report:")
#    print(classification_report(true_labels, predictions, 
#                              target_names=class_names, digits=4))
#    
#    #Individual class accuracy
#    print("\nIndividual Class Accuracy:")
#    for i, class_name in enumerate(class_names):
#        class_mask = true_labels == i
#        if class_mask.sum() > 0:
#            class_accuracy = (predictions[class_mask] == i).sum() / class_mask.sum()
#            print(f"{class_name}: {class_accuracy:.4f} ({class_mask.sum()} samples)")

#Print evaluation metrics
def print_metrics(true_labels, predictions, class_names):
    #Sklearn net class accuracy
    accuracy = accuracy_score(true_labels, predictions)
    print(f"\nOverall Accuracy: {accuracy:.4f}")

    #Sklearn classification report
    print("\nClassification Report:")
    print(classification_report(true_labels, predictions, 
                              target_names=class_names, digits=4))
    
    #Per-class sensitivity/recall (correctly named)
    print("\nPer-Class Sensitivity/Recall:")
    for i, class_name in enumerate(class_names):
        class_mask = true_labels == i
        if class_mask.sum() > 0:
            sensitivity = (predictions[class_mask] == i).sum() / class_mask.sum()
            print(f"{class_name}: {sensitivity:.4f} ({class_mask.sum()} samples)")
    
    # Additional binary classification metrics for clarity
    if len(class_names) == 2:
        # Confusion matrix elements
        tn = ((true_labels == 0) & (predictions == 0)).sum()
        fp = ((true_labels == 0) & (predictions == 1)).sum()
        fn = ((true_labels == 1) & (predictions == 0)).sum()
        tp = ((true_labels == 1) & (predictions == 1)).sum()
        
        # Calculate specific metrics
        sensitivity_malignant = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity_benign = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        print(f"\nBinary Classification Metrics:")
        print(f"Sensitivity (Malignant): {sensitivity_malignant:.4f} - Correctly identified malignant cases")
        print(f"Specificity (Benign): {specificity_benign:.4f} - Correctly identified benign cases")
        print(f"Overall Accuracy: {(tp + tn) / (tp + tn + fp + fn):.4f} - Overall correct predictions")

#Main function
def evaluate():
    print(f"Evaluating Swin Transformer on BreakHis test set ({MAGNIFICATION}X)")
    print(f"Using: {PROCESSER}")

    #Load dataset and model
    print("\nLoading model")
    model = load_model(MODEL_PATH, MODEL_TYPE, MODEL_CLASSES)
    print("Loading test data")
    test_loader = load_test_data(TEST_CSV, ORIGINAL_IMAGES)
    
    #Use model to get predictions on test set
    print("Generating predictions")
    true_labels, predictions, probabilities = get_predictions(model, test_loader)

    #Print evaluation metrics and confusion
    print_metrics(true_labels, predictions, CLASS_NAMES)
    print("\nGenerating confusion matrix")
    cm = plot_confusion_matrix(true_labels, predictions, CLASS_NAMES)
    
    #Save results
    results = {
        'true_labels': true_labels,
        'predictions': predictions,
        'probabilities': probabilities,
        'confusion_matrix': cm,
        'accuracy': accuracy_score(true_labels, predictions),
        'magnification': MAGNIFICATION
    }
    save_path = os.path.join(MODEL_RESULTS, f'evaluation_results_swin_BreakHis_{MAGNIFICATION}X.npz')
    np.savez(save_path, **results)
    print(f"\nResults saved to: {save_path}")
    
if __name__ == "__main__":
    evaluate()