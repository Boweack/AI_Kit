import pandas as pd
import os
import shutil
from sklearn.model_selection import train_test_split

#File locations of dataset csv and images
ORIGINAL_CSV = "C:/Users/bowes/Downloads/AI_Kit_Code/data/APTOS/train.csv"
ORIGINAL_IMAGES = "C:/Users/bowes/Downloads/AI_Kit_Code/data/APTOS/train_images/"

#Output file locations
SPLIT_BASE = "C:/Users/bowes/Downloads/AI_Kit_Code/data/APTOS_split/"
TRAIN_CSV = os.path.join(SPLIT_BASE, "train.csv")
VAL_CSV = os.path.join(SPLIT_BASE, "val.csv")
TEST_CSV = os.path.join(SPLIT_BASE, "test.csv")
TRAIN_IMAGES = os.path.join(SPLIT_BASE, "train_images/")
VAL_IMAGES = os.path.join(SPLIT_BASE, "val_images/")
TEST_IMAGES = os.path.join(SPLIT_BASE, "test_images/")

#Split APTOS dataset into 70% train, 15% validation, 15% test
#Maintains class distribution and handles multiple magnifications
#Creates new CSV files that can help search for image locations while preserving original dataset file structure
def split_aptos_data():
    # Read original CSV
    data = pd.read_csv(ORIGINAL_CSV)
    print(f"Total samples: {len(data)}")
    print(f"Class distribution:\n{data['diagnosis'].value_counts().sort_index()}")
    
    #First split: 70% train, 30% temp
    train_data, temp_data = train_test_split(
        data, 
        test_size=0.3, 
        random_state=42,
        stratify=data['diagnosis']
    )
    
    #Second split: 50% val, 50% test
    val_data, test_data = train_test_split(
        temp_data,
        test_size=0.5,
        random_state=42,
        stratify=temp_data['diagnosis']
    )
    
    #Create directories
    os.makedirs(SPLIT_BASE, exist_ok=True)
    os.makedirs(TRAIN_IMAGES, exist_ok=True)
    os.makedirs(VAL_IMAGES, exist_ok=True)
    os.makedirs(TEST_IMAGES, exist_ok=True)
    
    #Save the output CSVs
    train_data.to_csv(TRAIN_CSV, index=False)
    val_data.to_csv(VAL_CSV, index=False)
    test_data.to_csv(TEST_CSV, index=False)

    #Print split sizes
    print(f"\nSplit sizes:")
    print(f"Train: {len(train_data)} ({len(train_data)/len(data)*100:.1f}%)")
    print(f"Val: {len(val_data)} ({len(val_data)/len(data)*100:.1f}%)")
    print(f"Test: {len(test_data)} ({len(test_data)/len(data)*100:.1f}%)")
    
    #Training images
    for i, row in train_data.iterrows():
        img_name = row['id_code'] + '.png'
        src = os.path.join(ORIGINAL_IMAGES, img_name)
        dst = os.path.join(TRAIN_IMAGES, img_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
    
    #Validation images
    for i, row in val_data.iterrows():
        img_name = row['id_code'] + '.png'
        src = os.path.join(ORIGINAL_IMAGES, img_name)
        dst = os.path.join(VAL_IMAGES, img_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
    
    #Test images
    for i, row in test_data.iterrows():
        img_name = row['id_code'] + '.png'
        src = os.path.join(ORIGINAL_IMAGES, img_name)
        dst = os.path.join(TEST_IMAGES, img_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
    
    print(f"\nCSV files saved to: {SPLIT_BASE}")
    print("Original dataset has been preserved")

#Clean up existing split if they exsist
def clean_existing_split():
    if os.path.exists(SPLIT_BASE):
        print(f"Removing existing split at {SPLIT_BASE}")
        shutil.rmtree(SPLIT_BASE)

if __name__ == "__main__":
    clean_existing_split()
    split_aptos_data()