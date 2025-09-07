import torch
import torch.nn as nn
from open_clip import create_model_from_pretrained
import pandas as pd
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import multilabel_confusion_matrix, classification_report, accuracy_score
import seaborn as sns
from torch.utils.data import DataLoader

#Configure GPU/CPU
PROCESSER = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#Set file paths
MODEL_PATH = "C:/Users/bowes/Downloads/AI_Kit_Code/models/biomedclip_CheXpert_trained.pth"
TEST_CSV = "C:/Users/bowes/Downloads/AI_Kit_Code/data/CheXpert_split/test.csv"
ORIGINAL_BASE = "C:/Users/bowes/Downloads/AI_Kit_Code/data/CheXpert-v1.0-small/"
MODEL_RESULTS = "C:/Users/bowes/Downloads/AI_Kit_Code/results/"

#Configure model
MODEL_CLASSES = 14

#Set CheXpert class names
CLASS_NAMES = [
    'No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 
    'Lung Opacity', 'Lung Lesion', 'Edema', 'Consolidation', 
    'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 
    'Pleural Other', 'Fracture', 'Support Devices'
]

#Get BiomedCLIP transforms once
def get_biomedclip_transform():
    _, transform = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    return transform

#Load model from model path
def load_model(model_path, model_classes):
    #Load BiomedCLIP and extract vision encoder
    full_model, _ = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    model = full_model.visual

    # Get input features from Sequential head and replace with classification head
    in_features = model.head[-1].in_features
    model.head = nn.Linear(in_features, model_classes)
    
    model.load_state_dict(torch.load(model_path, map_location=PROCESSER))
    model = model.to(PROCESSER)
    model.eval()
    return model

#Takes a row from the csv and processes the path given to access the image for that row
#Once the image path is constructed with preprocessing to convert to readable format and normalize values
def load_image(row, base_dir, transform):
    csv_path = row['Path']
    path_parts = csv_path.split('/')
    if 'CheXpert-v1.0-small' in path_parts:
        idx = path_parts.index('CheXpert-v1.0-small')
        relative_parts = path_parts[idx+1:]
    else:
        relative_parts = path_parts
    
    img_path = os.path.join(base_dir, *relative_parts)
    if not img_path.endswith('.jpg'):
        img_path = img_path.replace(os.path.splitext(img_path)[1], '.jpg')
    
    img = Image.open(img_path).convert('RGB')
    
    #Extract labels
    labels = []
    for col in CLASS_NAMES:
        label_value = row[col]
        binary_label = 1.0 if label_value == 1.0 else 0.0
        labels.append(binary_label)
    
    return transform(img), torch.tensor(labels, dtype=torch.float32)

#Uses csv info to search files and load testing images. 
#Returns a dataloader with test images and labels
def load_test_data(csv_file, img_dir):
    transform = get_biomedclip_transform()
    
    data = pd.read_csv(csv_file)
    test_images = []
    test_labels = []
    
    for i, row in data.iterrows():
        image, labels = load_image(row, img_dir, transform)
        test_images.append(image)
        test_labels.append(labels)
    
    dataset = list(zip(test_images, test_labels))
    test_loader = DataLoader(dataset, batch_size=16, shuffle=False)
    return test_loader

#Generate predictions on test data
def get_predictions(model, test_loader, threshold=0.5):
    all_predictions = []
    all_probabilities = []
    all_labels = []
    
    #Use model but with no updating to the network
    with torch.no_grad():
        for images, labels in test_loader:
            if isinstance(images, list):
                images = torch.stack(images)
            
            images = images.to(PROCESSER)
            labels = labels.to(PROCESSER)
            
            outputs = model(images)
            probabilities = torch.sigmoid(outputs)
            predictions = (probabilities > threshold).float()
            
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return np.array(all_labels), np.array(all_predictions), np.array(all_probabilities)

#Plot performance of each class
def plot_per_pathology_metrics(true_labels, predictions, pathology_names):
    accuracies = []
    sensitivities = []
    specificities = []
    
    for i in range(len(pathology_names)):
        true_i = true_labels[:, i]
        pred_i = predictions[:, i]
        
        #Accuracy
        acc = (true_i == pred_i).mean()
        accuracies.append(acc)
        #Sensitivity
        if true_i.sum() > 0:
            sensitivity = ((true_i == 1) & (pred_i == 1)).sum() / (true_i == 1).sum()
        else:
            sensitivity = 0
        sensitivities.append(sensitivity)
        #Specificity
        if (true_i == 0).sum() > 0:
            specificity = ((true_i == 0) & (pred_i == 0)).sum() / (true_i == 0).sum()
        else:
            specificity = 0
        specificities.append(specificity)
    
    #Create bar plot
    fig, ax = plt.subplots(figsize=(12, 8))
    x = np.arange(len(pathology_names))
    width = 0.25
    
    ax.bar(x - width, accuracies, width, label='Accuracy')
    ax.bar(x, sensitivities, width, label='Sensitivity')
    ax.bar(x + width, specificities, width, label='Specificity')
    
    ax.set_xlabel('Pathology')
    ax.set_ylabel('Score')
    ax.set_title('Individual Pathology Performance - BiomedCLIP CheXpert')
    ax.set_xticks(x)
    ax.set_xticklabels(pathology_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    #Save bar plot
    os.makedirs(MODEL_RESULTS, exist_ok=True)
    plt.savefig(os.path.join(MODEL_RESULTS, 
                             'per_pathology_metrics_biomedclip_CheXpert.png'), 
                dpi=300, bbox_inches='tight')
    plt.show()

#Print detailed evaluation metrics
def print_metrics(true_labels, predictions, pathology_names):
    #Overall exact match accuracy (all labels correct)
    exact_match = (true_labels == predictions).all(axis=1).mean()
    print(f"\nExact Match Accuracy: {exact_match:.4f}")
    
    #Class metrics
    print("\nIndividual Class Performance:")
    print("-" * 80)
    print(f"{'Pathology':<30} {'Accuracy':<10} {'Sensitivity':<12} {'Specificity':<12} {'Support'}")
    print("-" * 80)
    
    for i, pathology in enumerate(pathology_names):
        true_i = true_labels[:, i]
        pred_i = predictions[:, i]
        
        acc = (true_i == pred_i).mean()
        
        #Sensitivity
        if true_i.sum() > 0:
            sensitivity = ((true_i == 1) & (pred_i == 1)).sum() / (true_i == 1).sum()
        else:
            sensitivity = 0
            
        #Specificity
        if (true_i == 0).sum() > 0:
            specificity = ((true_i == 0) & (pred_i == 0)).sum() / (true_i == 0).sum()
        else:
            specificity = 0
        
        support = true_i.sum()
        
        print(f"{pathology:<30} {acc:<10.4f} {sensitivity:<12.4f} {specificity:<12.4f} {int(support)}")

#Main evaluation function
def evaluate():
    print("Evaluating BiomedCLIP on CheXpert test set")
    print(f"Using: {PROCESSER}")
    
    #Loading dataset and model
    print("\nLoading model:")
    model = load_model(MODEL_PATH, MODEL_CLASSES)
    test_loader = load_test_data(TEST_CSV, ORIGINAL_BASE)
    
    #Get predictions
    print("Generating predictions:")
    true_labels, predictions, probabilities = get_predictions(model, test_loader)
    
    #Print and plot metrics
    print_metrics(true_labels, predictions, CLASS_NAMES)
    print("\nGenerating performance plot:")
    plot_per_pathology_metrics(true_labels, predictions, CLASS_NAMES)
    
    #Save results
    results = {
        'true_labels': true_labels,
        'predictions': predictions,
        'probabilities': probabilities,
        'pathology_names': CLASS_NAMES,
        'exact_match_accuracy': (true_labels == predictions).all(axis=1).mean()
    }
    
    save_path = os.path.join(MODEL_RESULTS, 'evaluation_results_biomedclip_CheXpert.npz')
    np.savez(save_path, **results)
    print(f"\nResults saved to: {save_path}")

if __name__ == "__main__":
    evaluate()