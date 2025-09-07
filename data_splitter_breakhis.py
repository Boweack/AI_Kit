import pandas as pd
import os
import shutil
from sklearn.model_selection import train_test_split

#File locations of dataset csv and images
ORIGINAL_CSV = "C:/Users/bowes/Downloads/AI_Kit_Code/data/BreaKHiis/Folds.csv"
ORIGINAL_IMAGES = "C:/Users/bowes/Downloads/AI_Kit_Code/data/BreaKHiis/BreaKHis_v1/"

#Output file locations
SPLIT_BASE = "C:/Users/bowes/Downloads/AI_Kit_Code/data/BreakHis_split/"
TRAIN_CSV = os.path.join(SPLIT_BASE, "train.csv")
VAL_CSV = os.path.join(SPLIT_BASE, "val.csv")
TEST_CSV = os.path.join(SPLIT_BASE, "test.csv")

#Split BreakHis dataset into 70% train, 15% validation, 15% test
#Maintains class distribution and handles multiple magnifications
#Creates new CSV files that can help search for image locations while preserving original dataset file structure
def split_breakhis_data():
    data = pd.read_csv(ORIGINAL_CSV)
    print(f"Total samples: {len(data)}")
    
    #Extract class labels from filename (works due to the unique file structure of breakhis)
    labels = []
    for filename in data['filename']:
        #B=benign=0, M=malignant=1
        basename = os.path.basename(filename)
        if '_B_' in basename:
            labels.append(0)
        elif '_M_' in basename:
            labels.append(1)
        else:
            #Handeling for incorrect value
            print(f"Warning: Cannot determine class for {filename}")
            labels.append(-1)
    
    data['label'] = labels
    #Remove any rows with incorrect label
    data = data[data['label'] != -1]
    
    print(f"Benign samples: {(data['label'] == 0).sum()}")
    print(f"Malignant samples: {(data['label'] == 1).sum()}")
    print(f"Magnifications available: {sorted(data['mag'].unique())}")
    
    #First split: 70% train, 30% temp
    train_data, temp_data = train_test_split(
        data, 
        test_size=0.3, 
        random_state=42,
        stratify=data['label']
    )
    
    #Second split: 50% val, 50% test
    val_data, test_data = train_test_split(
        temp_data,
        test_size=0.5,
        random_state=42,
        stratify=temp_data['label']
    )
    
    #Create base directory to put the dataaset in
    os.makedirs(SPLIT_BASE, exist_ok=True)
    
    #Save CSVs (keep original columns plus our label column)
    train_data.to_csv(TRAIN_CSV, index=False)
    val_data.to_csv(VAL_CSV, index=False)
    test_data.to_csv(TEST_CSV, index=False)
    
    #Print split sizes
    print(f"\nSplit sizes:")
    print(f"Train: {len(train_data)} ({len(train_data)/len(data)*100:.1f}%)")
    print(f"Val: {len(val_data)} ({len(val_data)/len(data)*100:.1f}%)")
    print(f"Test: {len(test_data)} ({len(test_data)/len(data)*100:.1f}%)")
    
    #Print class distribution for splits
    print("\nClass distribution in splits:")
    print(f"Train | Benign: {(train_data['label'] == 0).sum()}, Malignant: {(train_data['label'] == 1).sum()}")
    print(f"Val | Benign: {(val_data['label'] == 0).sum()}, Malignant: {(val_data['label'] == 1).sum()}")
    print(f"Test | Benign: {(test_data['label'] == 0).sum()}, Malignant: {(test_data['label'] == 1).sum()}")
    
    print(f"\nCSV files saved to: {SPLIT_BASE}")
    print("Original dataset has been preserved")

#Clean up existing split if they exsist
def clean_existing_split():
    if os.path.exists(SPLIT_BASE):
        print(f"Removing existing split at {SPLIT_BASE}")
        shutil.rmtree(SPLIT_BASE)

if __name__ == "__main__":
    clean_existing_split()
    split_breakhis_data()