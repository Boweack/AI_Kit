import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import timm
import pandas as pd
from PIL import Image
import os

#Configure GPU/CPU
PROCESSER = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#Set file paths (keep your existing)
TRAIN_CSV = "C:/Users/bowes/Downloads/AI_Kit_Code/data/APTOS_split/train.csv"
VAL_CSV = "C:/Users/bowes/Downloads/AI_Kit_Code/data/APTOS_split/val.csv"
TRAIN_IMAGES = "C:/Users/bowes/Downloads/AI_Kit_Code/data/APTOS_split/train_images/"
VAL_IMAGES = "C:/Users/bowes/Downloads/AI_Kit_Code/data/APTOS_split/val_images/"

#Configure model
LEARNING_RATE = 1e-4
EPOCHS = 10
BATCH_SIZE = 16
NUM_CLASSES = 5

#Set model path
MODEL_PATH = "C:/Users/bowes/Downloads/AI_Kit_Code/models/htcnet_APTOS_trained.pth"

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

#Load image with preprocessing
def load_image(row, img_dir):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img_name = row['id_code'] + '.png'
    img_path = os.path.join(img_dir, img_name)
    img = Image.open(img_path).convert('RGB')
    label = row['diagnosis']
    
    return transform(img), label

#Load training and validation data
def get_data_loaders():
    train_df = pd.read_csv(TRAIN_CSV)
    train_images = []
    train_labels = []
    
    print(f"Loading {len(train_df)} training images...")
    for idx, row in train_df.iterrows():
        img, label = load_image(row, TRAIN_IMAGES)
        train_images.append(img)
        train_labels.append(label)
    
    val_df = pd.read_csv(VAL_CSV)
    val_images = []
    val_labels = []
    
    print(f"Loading {len(val_df)} validation images...")
    for idx, row in val_df.iterrows():
        img, label = load_image(row, VAL_IMAGES)
        val_images.append(img)
        val_labels.append(label)
    
    train_dataset = list(zip(train_images, train_labels))
    val_dataset = list(zip(val_images, val_labels))
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return train_loader, val_loader

#Train HTC-Net model on APTOS data
def train():
    print(f"Training HTC-Net on APTOS dataset using {PROCESSER}")
    
    #Load data
    train_loader, val_loader = get_data_loaders()
    
    #Create HTC-Net model
    model = HTCNet(num_classes=NUM_CLASSES)
    model = model.to(PROCESSER)
    
    #Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    #Training loop
    best_acc = 0.0
    for epoch in range(EPOCHS):
        #Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(PROCESSER)
            labels = torch.tensor(labels).to(PROCESSER)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        
        #Validation
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(PROCESSER)
                labels = torch.tensor(labels).to(PROCESSER)
                
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        #Calculate metrics
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        avg_loss = train_loss / len(train_loader)
        
        print(f'Epoch [{epoch+1}/{EPOCHS}] '
              f'Loss: {avg_loss:.4f} '
              f'Train Acc: {train_acc:.2f}% '
              f'Val Acc: {val_acc:.2f}%')
        
        #Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f'Model saved with validation accuracy: {val_acc:.2f}%')
    
    print(f'\nBest validation accuracy: {best_acc:.2f}%')
    print(f'Model saved to: {MODEL_PATH}')

if __name__ == "__main__":
    train()