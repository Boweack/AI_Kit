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
MODEL_PATH = "C:/Users/bowes/Downloads/AI_Kit_Code/models/htcnet_APTOS_trained.pth"
TEST_CSV = "C:/Users/bowes/Downloads/AI_Kit_Code/data/APTOS_split/test.csv"
TEST_IMAGES = "C:/Users/bowes/Downloads/AI_Kit_Code/data/APTOS_split/test_images/"
MODEL_RESULTS = "C:/Users/bowes/Downloads/AI_Kit_Code/results/"

#Configure model
MODEL_CLASSES = 5

#Set APTOS class names
CLASS_NAMES = [
    'No DR',           
    'Mild DR',           
    'Moderate DR',     
    'Severe DR',       
    'Proliferative DR' 
]

#Simple HTC-Net implementation (CNN + Transformer hybrid)
class HTCNet(nn.Module):
    def __init__(self, num_classes=5):
        super(HTCNet, self).__init__()
        
        # CNN backbone (ResNet as encoder)
        self.cnn_backbone = timm.create_model('resnet50', pretrained=True, features_only=True)
        
        # Transformer component (Vision Transformer)
        self.transformer = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0)
        
        # Feature fusion
        self.feature_fusion = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(2048, 768),  # ResNet50 features -> ViT dimension
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(768 + 768, 512),  # CNN features + Transformer features
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        # CNN path - extract deep features
        cnn_features = self.cnn_backbone(x)[-1]  # Take the deepest feature map
        cnn_pooled = self.feature_fusion(cnn_features)
        
        # Transformer path  
        transformer_features = self.transformer.forward_features(x)
        transformer_pooled = transformer_features.mean(dim=1)  # Global average pooling
        
        # Fuse features
        combined_features = torch.cat([cnn_pooled, transformer_pooled], dim=1)
        
        # Classification
        output = self.classifier(combined_features)
        return output

#Load model from model path
def load_model(model_path, model_classes):
    model = HTCNet(num_classes=model_classes)
    model.load_state_dict(torch.load(model_path, map_location=PROCESSER))
    model = model.to(PROCESSER)
    model.eval()
    return model

#Returns testing data as a DataLoader with preprocessing to conver to a readable format and to normalize values
def load_test_data(csv_file, img_dir):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    data = pd.read_csv(csv_file)
    test_images = []
    test_labels = []
    
    for i, row in data.iterrows():
        img_name = row['id_code'] + '.png'
        label = row['diagnosis']
        img_path = os.path.join(img_dir, img_name)
        
        image = Image.open(img_path).convert('RGB')
        image = transform(image)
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
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    
    plt.title('Confusion Matrix - HTC-Net APTOS')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    
    #Save CM to model reulst directory
    os.makedirs(MODEL_RESULTS, exist_ok=True)
    plt.savefig(os.path.join(MODEL_RESULTS, 'confusion_matrix_htcnet_APTOS.png'), 
                dpi=300, bbox_inches='tight')
    plt.show()
    return cm

#Print evaluation metrics
def print_metrics(true_labels, predictions, class_names):
    #Sklearn net class accuracy
    accuracy = accuracy_score(true_labels, predictions)
    print(f"\nOverall Accuracy: {accuracy:.4f}")

    #Sklearn classification report
    print("\nClassification Report:")
    print(classification_report(true_labels, predictions, 
                              target_names=class_names, digits=4))
    
    #Individual class accuracy
    print("\nIndividual Class Accuracy:")
    for i, class_name in enumerate(class_names):
        class_mask = true_labels == i
        if class_mask.sum() > 0:
            class_accuracy = (predictions[class_mask] == i).sum() / class_mask.sum()
            print(f"{class_name}: {class_accuracy:.4f} ({class_mask.sum()} samples)")

#Main function
def evaluate():
    print("Evaluating HTC-Net on APTOS dataset")
    print(f"Using: {PROCESSER}")

    #Load dataset and model
    print("\nLoading model")
    model = load_model(MODEL_PATH, MODEL_CLASSES)
    print("Loading test data")
    test_loader = load_test_data(TEST_CSV, TEST_IMAGES)
    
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
        'accuracy': accuracy_score(true_labels, predictions)
    }
    save_path = os.path.join(MODEL_RESULTS, 'evaluation_results_htcnet_APTOS.npz')
    np.savez(save_path, **results)
    print(f"\nResults saved to: {save_path}")

if __name__ == "__main__":
    evaluate()