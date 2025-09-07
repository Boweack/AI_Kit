import pandas as pd
import os
import shutil
from sklearn.model_selection import train_test_split

#File locations of dataset csv and images
ORIGINAL_CSV = "C:/Users/bowes/Downloads/AI_Kit_Code/data/CheXpert-v1.0-small/train.csv"
ORIGINAL_BASE = "C:/Users/bowes/Downloads/AI_Kit_Code/data/CheXpert-v1.0-small/"

#Output file locations
SPLIT_BASE = "C:/Users/bowes/Downloads/AI_Kit_Code/data/CheXpert_split/"
TRAIN_CSV = os.path.join(SPLIT_BASE, "train.csv")
VAL_CSV = os.path.join(SPLIT_BASE, "val.csv")
TEST_CSV = os.path.join(SPLIT_BASE, "test.csv")

#Split BreakHis dataset into 70% train, 15% validation, 15% test
#Maintains class distribution for the 14 pathologies and handles multiple magnifications
#Creates new CSV files that can help search for image locations while preserving original dataset file structure
def split_chexpert_data():
    data = pd.read_csv(ORIGINAL_CSV)
    print(f"Total samples: {len(data)}")
    
    #Filter Mac files
    initial_len = len(data)
    data = data[~data['Path'].str.contains('\\._', na=False, regex=False)]
    if len(data) < initial_len:
        print(f"Filtered out {initial_len - len(data)} system files")
    
    #Pathology labels
    pathology_columns = [
        'No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 
        'Lung Opacity', 'Lung Lesion', 'Edema', 'Consolidation', 
        'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 
        'Pleural Other', 'Fracture', 'Support Devices'
    ]
    
    #Check pathology columns
    existing_pathology_columns = [col for col in pathology_columns if col in data.columns]    
    #Create a stratification column based on presence of any pathology
    #Convert NaN to 0, -1 to 0, and 1 to 1 (-1 means uncertain)
    data['has_pathology'] = 0
    for col in existing_pathology_columns:
        data['has_pathology'] = data['has_pathology'] | (data[col] == 1.0).astype(int)
       
    print(f"Normal cases (no pathology): {(data['has_pathology'] == 0).sum()}")
    print(f"Abnormal cases (has pathology): {(data['has_pathology'] == 1).sum()}")
    stratify_column = 'has_pathology'
    
    # Limit dataset size for manageable training (can be removed for full dataset)
    if len(data) > 20000:
        print(f"\nLimiting to 20000 samples for manageable training")
        #Use stratified sampling to maintain class balance
        if stratify_column == 'has_pathology':
            #Sample proportionally from each class
            normal_ratio = (data['has_pathology'] == 0).sum() / len(data)
            #abnormal_ratio = (data['has_pathology'] == 1).sum() / len(data)
            
            normal_samples = int(20000 * normal_ratio)
            abnormal_samples = 20000 - normal_samples
            
            normal_data = data[data['has_pathology'] == 0].sample(n=min(normal_samples, (data['has_pathology'] == 0).sum()), random_state=42)
            abnormal_data = data[data['has_pathology'] == 1].sample(n=min(abnormal_samples, (data['has_pathology'] == 1).sum()), random_state=42)
            
            data = pd.concat([normal_data, abnormal_data]).sample(frac=1, random_state=42).reset_index(drop=True)
        else:
            # Simple random sampling if no stratification
            data = data.sample(n=20000, random_state=42)
    
    #First split: 70% train, 30% temp
    #try:
    train_data, temp_data = train_test_split(
        data, 
        test_size=0.3, 
        random_state=42,
        stratify=data[stratify_column] if stratify_column != 'patient_id' else None
    )
    #except Exception as e:
    #    print(f"Stratification failed: {e}")
    #    print("Falling back to random split")
    #    train_data, temp_data = train_test_split(
    #        data, 
    #        test_size=0.3, 
    #        random_state=42
    #    )
    
    #Second split: 50% val, 50% test
    #try:
    val_data, test_data = train_test_split(
        temp_data,
        test_size=0.5,
        random_state=42,
        stratify=temp_data[stratify_column] if stratify_column in temp_data.columns and stratify_column != 'patient_id' else None
    )
    #except:
    #    val_data, test_data = train_test_split(
    #        temp_data,
    #        test_size=0.5,
    #        random_state=42
    #    )
    
    print(f"\nSplit sizes:")
    print(f"Train: {len(train_data)} ({len(train_data)/len(data)*100:.1f}%)")
    print(f"Val: {len(val_data)} ({len(val_data)/len(data)*100:.1f}%)")
    print(f"Test: {len(test_data)} ({len(test_data)/len(data)*100:.1f}%)")
    
    #Create base directory to put the dataset in
    os.makedirs(SPLIT_BASE, exist_ok=True)
    
    #Remove temporary columns
    columns_to_drop = []
    if 'has_pathology' in train_data.columns:
        columns_to_drop.append('has_pathology')
    if 'patient_id' in train_data.columns:
        columns_to_drop.append('patient_id')
    
    if columns_to_drop:
        train_data = train_data.drop(columns_to_drop, axis=1)
        val_data = val_data.drop(columns_to_drop, axis=1)
        test_data = test_data.drop(columns_to_drop, axis=1)
    
    #Save CSVs (keep original columns plus our label column)
    train_data.to_csv(TRAIN_CSV, index=False)
    val_data.to_csv(VAL_CSV, index=False)
    test_data.to_csv(TEST_CSV, index=False)
    
    #Print pathology distribution summary if columns exist
    #if existing_pathology_columns:
    #    print("\nPathology presence in training set:")
    #    for i, col in enumerate(existing_pathology_columns[:5]):  # Show first 5 pathologies
    #        positive = (train_data[col] == 1.0).sum()
    #        print(f"{col}: {positive} positive cases")
    
    print(f"CSV files saved to: {SPLIT_BASE}")
    print("Original dataset has been preserved")

#Clean up existing split (for rerunning)
def clean_existing_split():
    if os.path.exists(SPLIT_BASE):
        print(f"Removing existing split at {SPLIT_BASE}")
        shutil.rmtree(SPLIT_BASE)

if __name__ == "__main__":
    clean_existing_split()
    split_chexpert_data()