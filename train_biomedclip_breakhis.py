import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from open_clip import create_model_from_pretrained, get_tokenizer
import pandas as pd
from PIL import Image
import os

#Configure GPU/CPU
PROCESSER = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#Set file paths
TRAIN_CSV = "C:/Users/bowes/Downloads/AI_Kit_Code/data/BreakHis_split/train.csv"
VAL_CSV = "C:/Users/bowes/Downloads/AI_Kit_Code/data/BreakHis_split/val.csv"
ORIGINAL_IMAGES = "C:/Users/bowes/Downloads/AI_Kit_Code/data/BreaKHiis/BreaKHis_v1/"

#Configure model
LEARNING_RATE = 1e-4
EPOCHS = 10
BATCH_SIZE = 16
NUM_CLASSES = 2  #Binary: Benign 0 | Malignant 1
MAGNIFICATION = 400  #40, 100, 200, or 400

#Set model path
MODEL_PATH = f"C:/Users/bowes/Downloads/AI_Kit_Code/models/biomedclip_BreakHis_{MAGNIFICATION}X_trained.pth"

#Get BiomedCLIP transforms once
def get_biomedclip_transform():
    _, transform = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    return transform

#Load image with preprocessing
def load_image(row, base_dir, transform):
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

#Load training and validation data filtered by magnification
def get_data_loaders():
    transform = get_biomedclip_transform()
    
    #Load training data filtered by magnification
    train_df = pd.read_csv(TRAIN_CSV)
    train_df = train_df[train_df['mag'] == MAGNIFICATION]
    train_images = []
    train_labels = []
    
    print(f"Loading {len(train_df)} training images...")
    for idx, row in train_df.iterrows():
        img, label = load_image(row, ORIGINAL_IMAGES, transform)
        train_images.append(img)
        train_labels.append(label)
    
    #Load validation data filtered by magnification
    val_df = pd.read_csv(VAL_CSV)
    val_df = val_df[val_df['mag'] == MAGNIFICATION]
    val_images = []
    val_labels = []
    
    print(f"Loading {len(val_df)} validation images...")
    for idx, row in val_df.iterrows():
        img, label = load_image(row, ORIGINAL_IMAGES, transform)
        val_images.append(img)
        val_labels.append(label)
    
    train_dataset = list(zip(train_images, train_labels))
    val_dataset = list(zip(val_images, val_labels))
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return train_loader, val_loader

#Train BiomedCLIP model on BreakHis data
def train():
    print(f"Training BiomedCLIP on BreakHis dataset ({MAGNIFICATION}X) using {PROCESSER}")
    
    #Load data
    train_loader, val_loader = get_data_loaders()
    
    #Load BiomedCLIP and extract vision encoder
    full_model, _ = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    model = full_model.visual

    # Get input features from Sequential head and replace with classification head
    in_features = model.head[-1].in_features
    model.head = nn.Linear(in_features, NUM_CLASSES)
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