import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import timm
import pandas as pd
from PIL import Image
import os

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Dataset paths
TRAIN_CSV = "C:/Users/bowes/Downloads/AI_Kit_Code/data/CheXpert_split/train.csv"
VAL_CSV = "C:/Users/bowes/Downloads/AI_Kit_Code/data/CheXpert_split/val.csv"
ORIGINAL_BASE = "C:/Users/bowes/Downloads/AI_Kit_Code/data/CheXpert-v1.0-small/"

# Training parameters
LEARNING_RATE = 1e-4
EPOCHS = 10
BATCH_SIZE = 16
NUM_CLASSES = 14  # 14 pathology labels

# Model save path
MODEL_PATH = "C:/Users/bowes/Downloads/AI_Kit_Code/models/htcnet_CheXpert_trained.pth"

# CheXpert pathology columns
PATHOLOGY_COLUMNS = [
    'No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 
    'Lung Opacity', 'Lung Lesion', 'Edema', 'Consolidation', 
    'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 
    'Pleural Other', 'Fracture', 'Support Devices'
]

#Simple HTC-Net implementation (CNN + Transformer hybrid)
class HTCNet(nn.Module):
    def __init__(self, num_classes=14):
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

# Load and preprocess a single chest X-ray image with its multi-labels
# Handles CheXpert's multi-label format and uncertain labels
def load_image(row, base_dir):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Get image path from CSV
    csv_path = row['Path']
    
    # Extract relative path
    path_parts = csv_path.split('/')
    if 'CheXpert-v1.0-small' in path_parts:
        idx = path_parts.index('CheXpert-v1.0-small')
        relative_parts = path_parts[idx+1:]
    else:
        relative_parts = path_parts
    
    # Construct full path
    img_path = os.path.join(base_dir, *relative_parts)
    
    # Ensure .jpg extension
    if not img_path.endswith('.jpg'):
        img_path = img_path.replace(os.path.splitext(img_path)[1], '.jpg')
    
    img = Image.open(img_path).convert('RGB')
    
    # Extract multi-labels (convert uncertain -1 to 0)
    labels = []
    for col in PATHOLOGY_COLUMNS:
        label_value = row[col]
        binary_label = 1.0 if label_value == 1.0 else 0.0
        labels.append(binary_label)
    
    return transform(img), torch.tensor(labels, dtype=torch.float32)

# Create data loaders for training and validation sets
# Handles multi-label data format
def get_data_loaders():
    # Load training data
    train_df = pd.read_csv(TRAIN_CSV)
    train_images = []
    train_labels = []
    
    print(f"Loading {len(train_df)} training images...")
    for idx, row in train_df.iterrows():
        try:
            img, labels = load_image(row, ORIGINAL_BASE)
            train_images.append(img)
            train_labels.append(labels)
            
            if (idx + 1) % 1000 == 0:
                print(f"Loaded {idx + 1} training images...")
        except Exception as e:
            print(f"Error loading training image {idx}: {e}")
    
    # Load validation data
    val_df = pd.read_csv(VAL_CSV)
    val_images = []
    val_labels = []
    
    print(f"Loading {len(val_df)} validation images...")
    for idx, row in val_df.iterrows():
        try:
            img, labels = load_image(row, ORIGINAL_BASE)
            val_images.append(img)
            val_labels.append(labels)
        except Exception as e:
            print(f"Error loading validation image {idx}: {e}")
    
    print(f"Successfully loaded {len(train_images)} training and {len(val_images)} validation images")
    
    # Create datasets and loaders
    train_dataset = list(zip(train_images, train_labels))
    val_dataset = list(zip(val_images, val_labels))
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return train_loader, val_loader

# Calculate accuracy for multi-label classification
# Considers prediction correct if ALL labels match
def calculate_multilabel_accuracy(outputs, labels, threshold=0.5):
    predictions = (torch.sigmoid(outputs) > threshold).float()
    correct = (predictions == labels).float()
    sample_acc = (correct.sum(dim=1) == labels.size(1)).float().mean()
    return sample_acc.item()

# Train HTC-Net model on CheXpert dataset
# Multi-label classification for 14 chest pathologies
def train():
    print(f"Training HTC-Net on CheXpert dataset using {DEVICE}")
    
    # Load data
    train_loader, val_loader = get_data_loaders()
    
    # Create HTC-Net model
    model = HTCNet(num_classes=NUM_CLASSES)
    model = model.to(DEVICE)
    
    # Loss and optimizer for multi-label
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        # Training phase
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            batch_acc = calculate_multilabel_accuracy(outputs, labels)
            train_acc += batch_acc
            
            if (batch_idx + 1) % 50 == 0:
                print(f'Epoch [{epoch+1}] Batch [{batch_idx+1}/{len(train_loader)}] Loss: {loss.item():.4f}')
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                batch_acc = calculate_multilabel_accuracy(outputs, labels)
                val_acc += batch_acc
        
        # Calculate metrics
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_train_acc = 100 * train_acc / len(train_loader)
        avg_val_acc = 100 * val_acc / len(val_loader)
        
        print(f'Epoch [{epoch+1}/{EPOCHS}] '
              f'Train Loss: {avg_train_loss:.4f} '
              f'Val Loss: {avg_val_loss:.4f} '
              f'Train Acc: {avg_train_acc:.2f}% '
              f'Val Acc: {avg_val_acc:.2f}%')
        
        # Save best model
        if avg_val_acc > best_acc:
            best_acc = avg_val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f'Model saved with validation accuracy: {avg_val_acc:.2f}%')
    
    print(f'\nTraining complete! Best validation accuracy: {best_acc:.2f}%')
    print(f'Model saved to: {MODEL_PATH}')

if __name__ == "__main__":
    train()