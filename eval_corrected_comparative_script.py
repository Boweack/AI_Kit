# Note: This script combines techniques from multiple sources:
# - pandas DataFrame operations: https://pandas.pydata.org/docs/user_guide/
# - matplotlib/seaborn plotting: https://matplotlib.org/stable/gallery/ and https://seaborn.pydata.org/examples/
# - sklearn metrics: https://scikit-learn.org/stable/modules/model_evaluation.html
# - numpy array operations: https://numpy.org/doc/stable/user/basics.html

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, precision_recall_fscore_support
import os
from pathlib import Path

# Configuration
RESULTS_DIR = "C:/Users/bowes/Downloads/AI_Kit_Code/results/"
OUTPUT_DIR = "C:/Users/bowes/Downloads/AI_Kit_Code/analysis/"

# Dataset and model configurations
DATASETS = {
    'APTOS': {
        'classes': ['No DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR'],
        'type': 'multiclass',
        'magnification': None
    },
    'BreakHis': {
        'classes': ['Benign', 'Malignant'], 
        'type': 'binary',
        'magnification': '400X'
    },
    'CheXpert': {
        'classes': ['No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 
                   'Lung Opacity', 'Lung Lesion', 'Edema', 'Consolidation', 
                   'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 
                   'Pleural Other', 'Fracture', 'Support Devices'],
        'type': 'multilabel',
        'magnification': None
    }
}

MODELS = ['swin', 'biomedclip', 'htcnet', 'resnet50']

def ensure_output_dir():
    """Create output directory if it doesn't exist"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_results():
    """Load all .npz result files and organize data"""
    results = {}
    
    for dataset in DATASETS.keys():
        results[dataset] = {}
        
        for model in MODELS:
            # Construct filename based on dataset and model
            if dataset == 'BreakHis':
                filename = f"evaluation_results_{model}_{dataset}_400X.npz"
            else:
                filename = f"evaluation_results_{model}_{dataset}.npz"
            
            filepath = os.path.join(RESULTS_DIR, filename)
            
            if os.path.exists(filepath):
                data = np.load(filepath, allow_pickle=True)
                results[dataset][model] = {
                    'true_labels': data['true_labels'],
                    'predictions': data['predictions'],
                    'probabilities': data['probabilities'] if 'probabilities' in data else None,
                    'accuracy': data.get('accuracy', None),
                    'exact_match_accuracy': data.get('exact_match_accuracy', None)
                }
                print(f"Loaded: {filename}")
            else:
                print(f"Warning: {filename} not found")
                
    return results

# FIXED: calculate_comprehensive_metrics function with proper handling of binary, multiclass, and multilabel
def calculate_comprehensive_metrics(results):
    """Calculate comprehensive metrics for all models and datasets"""
    metrics_summary = []
    
    for dataset, models in results.items():
        dataset_config = DATASETS[dataset]
        
        for model, data in models.items():
            true_labels = data['true_labels']
            predictions = data['predictions']
            
            if dataset_config['type'] == 'multilabel':
                # MULTILABEL CLASSIFICATION (CheXpert)
                # Multiple independent binary classifications
                exact_match = (true_labels == predictions).all(axis=1).mean()
                
                # Per-label metrics
                class_metrics = []
                for i, class_name in enumerate(dataset_config['classes']):
                    true_i = true_labels[:, i]
                    pred_i = predictions[:, i]
                    
                    # Per-label accuracy (label-wise accuracy)
                    per_class_accuracy = (true_i == pred_i).mean()
                    
                    # True Positives, False Positives, True Negatives, False Negatives
                    tp = ((true_i == 1) & (pred_i == 1)).sum()
                    fp = ((true_i == 0) & (pred_i == 1)).sum()
                    tn = ((true_i == 0) & (pred_i == 0)).sum()
                    fn = ((true_i == 1) & (pred_i == 0)).sum()
                    
                    # Precision (positive predictive value)
                    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                    
                    # Recall/Sensitivity (true positive rate)
                    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                    
                    # Specificity (true negative rate)
                    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                    
                    # F1 Score
                    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                    
                    class_metrics.append({
                        'class': class_name,
                        'per_class_accuracy': per_class_accuracy,
                        'recall': recall,
                        'precision': precision,
                        'specificity': specificity,
                        'f1_score': f1_score,
                        'support': int(true_i.sum())
                    })
                
                metrics_summary.append({
                    'dataset': dataset,
                    'model': model,
                    'overall_accuracy': exact_match,
                    'mean_class_accuracy': np.mean([m['per_class_accuracy'] for m in class_metrics]),
                    'mean_precision': np.mean([m['precision'] for m in class_metrics]),
                    'mean_recall': np.mean([m['recall'] for m in class_metrics]),
                    'mean_specificity': np.mean([m['specificity'] for m in class_metrics]),
                    'mean_f1_score': np.mean([m['f1_score'] for m in class_metrics]),
                    'class_metrics': class_metrics
                })
                
            elif dataset_config['type'] == 'multiclass':
                # MULTICLASS CLASSIFICATION (APTOS)
                # Multiple mutually exclusive classes (exactly one true per sample)
                overall_accuracy = (true_labels == predictions).mean()
                
                # Per-class metrics using sklearn
                precision, recall, f1, support = precision_recall_fscore_support(
                    true_labels, predictions, average=None, zero_division=0
                )
                
                class_metrics = []
                for i, class_name in enumerate(dataset_config['classes']):
                    # One-vs-rest accuracy for multiclass
                    true_positives = ((true_labels == i) & (predictions == i)).sum()
                    true_negatives = ((true_labels != i) & (predictions != i)).sum()
                    total_samples = len(true_labels)
                    per_class_accuracy = (true_positives + true_negatives) / total_samples
                    
                    class_metrics.append({
                        'class': class_name,
                        'per_class_accuracy': per_class_accuracy,  # One-vs-rest accuracy
                        'recall': recall[i],                       # Class sensitivity 
                        'precision': precision[i],                 # Class precision
                        'f1_score': f1[i],                        # Class F1
                        'support': int(support[i])                 # Number of true samples for this class
                    })
                
                metrics_summary.append({
                    'dataset': dataset,
                    'model': model,
                    'overall_accuracy': overall_accuracy,
                    'mean_class_accuracy': np.mean([m['per_class_accuracy'] for m in class_metrics]),
                    'mean_precision': np.mean(precision),
                    'mean_recall': np.mean(recall), 
                    'mean_f1_score': np.mean(f1),
                    'class_metrics': class_metrics
                })
                
            elif dataset_config['type'] == 'binary':
                # BINARY CLASSIFICATION (BreakHis)
                # Two mutually exclusive classes, often focus on positive class metrics
                overall_accuracy = (true_labels == predictions).mean()
                
                # Per-class metrics using sklearn
                precision, recall, f1, support = precision_recall_fscore_support(
                    true_labels, predictions, average=None, zero_division=0
                )
                
                class_metrics = []
                for i, class_name in enumerate(dataset_config['classes']):
                    # For binary, per-class accuracy is just the recall for that class
                    class_mask = true_labels == i
                    per_class_recall = (predictions[class_mask] == i).sum() / max(class_mask.sum(), 1)
                    
                    class_metrics.append({
                        'class': class_name,
                        'per_class_accuracy': per_class_recall,    # For binary, this is recall
                        'recall': recall[i],                       # Same as above, but from sklearn
                        'precision': precision[i],                 # Class precision
                        'f1_score': f1[i],                        # Class F1
                        'support': int(support[i])                 # Number of samples for this class
                    })
                
                # For binary, we often care more about balanced accuracy (mean recall)
                metrics_summary.append({
                    'dataset': dataset,
                    'model': model,
                    'overall_accuracy': overall_accuracy,
                    'mean_class_recall': np.mean(recall),         # Balanced accuracy for binary
                    'mean_precision': np.mean(precision),
                    'mean_recall': np.mean(recall),
                    'mean_f1_score': np.mean(f1),
                    'class_metrics': class_metrics
                })
    
    return metrics_summary

# Corrected plotting functions
def create_overall_comparison_plots(metrics_summary):
    """Create comprehensive comparison plots"""
    
    # Convert to DataFrame for easier plotting
    df_list = []
    for metric in metrics_summary:
        # Handle different classification types properly
        dataset_type = DATASETS[metric['dataset']]['type']
        
        if dataset_type == 'binary':
            # For binary: use mean class recall (balanced accuracy)
            class_metric_value = metric.get('mean_class_recall', 0)
            class_metric_label = 'Mean_Class_Recall'
        else:
            # For multiclass and multilabel: use mean class accuracy
            class_metric_value = metric.get('mean_class_accuracy', 0) 
            class_metric_label = 'Mean_Class_Accuracy'
            
        df_list.append({
            'Dataset': metric['dataset'],
            'Model': metric['model'],
            'Overall_Accuracy': metric['overall_accuracy'],
            'Mean_F1_Score': metric['mean_f1_score'],
            'Class_Metric': class_metric_value,
            'Class_Metric_Label': class_metric_label
        })
    
    df = pd.DataFrame(df_list)
    
    # Plots remain the same, but now with correct underlying data
    plt.figure(figsize=(15, 6))
    
    plt.subplot(1, 3, 1)
    pivot_acc = df.pivot(index='Model', columns='Dataset', values='Overall_Accuracy')
    sns.heatmap(pivot_acc, annot=True, fmt='.3f', cmap='RdYlGn', 
                cbar_kws={'label': 'Overall Accuracy'})  # Clear labeling
    plt.title('Overall Accuracy by Model and Dataset')
    plt.ylabel('Model')
    
    plt.subplot(1, 3, 2)
    pivot_f1 = df.pivot(index='Model', columns='Dataset', values='Mean_F1_Score')
    sns.heatmap(pivot_f1, annot=True, fmt='.3f', cmap='RdYlGn',
                cbar_kws={'label': 'F1 Score'})
    plt.title('Mean F1 Score by Model and Dataset')
    plt.ylabel('Model')
    
    plt.subplot(1, 3, 3)
    # Bar plot for overall comparison - ONLY overall accuracy
    df_melted = df.melt(id_vars=['Dataset', 'Model'], 
                       value_vars=['Overall_Accuracy'],  # Only one accuracy metric
                       var_name='Metric', value_name='Score')
    sns.barplot(data=df_melted, x='Dataset', y='Score', hue='Model')
    plt.title('Overall Accuracy Comparison')
    plt.ylabel('Overall Accuracy')
    plt.xticks(rotation=45)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'overall_model_comparison.png'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def create_per_class_analysis(metrics_summary):
    """Create detailed per-class performance analysis for all classification types"""
    
    for dataset in DATASETS.keys():
        dataset_metrics = [m for m in metrics_summary if m['dataset'] == dataset]
        
        if not dataset_metrics:
            continue
            
        dataset_config = DATASETS[dataset]
        classification_type = dataset_config['type']
        
        if classification_type == 'binary':
            # BINARY CLASSIFICATION (BreakHis)
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle(f'{dataset} - Binary Classification Performance Analysis', fontsize=16)
            
            # Prepare binary classification data
            binary_data = []
            for metric in dataset_metrics:
                malignant_recall = 0
                benign_recall = 0
                overall_f1 = metric['mean_f1_score']
                overall_precision = metric.get('mean_precision', 0)
                
                # Find class-specific metrics
                for class_metric in metric['class_metrics']:
                    if class_metric['class'] == 'Malignant':
                        malignant_recall = class_metric.get('recall', 0)
                    elif class_metric['class'] == 'Benign':
                        benign_recall = class_metric.get('recall', 0)
                
                binary_data.append({
                    'Model': metric['model'],
                    'Overall_Accuracy': metric['overall_accuracy'],
                    'Sensitivity_Malignant': malignant_recall,
                    'Specificity_Benign': benign_recall,
                    'Mean_F1_Score': overall_f1,
                    'Mean_Precision': overall_precision
                })
            
            binary_df = pd.DataFrame(binary_data)
            
            # Plot binary-specific metrics
            x_pos = range(len(binary_df))
            width = 0.35
            
            axes[0,0].bar([p - width/2 for p in x_pos], binary_df['Sensitivity_Malignant'], 
                         width, label='Sensitivity (Malignant)', alpha=0.8)
            axes[0,0].bar([p + width/2 for p in x_pos], binary_df['Specificity_Benign'], 
                         width, label='Recall (Benign)', alpha=0.8)
            axes[0,0].set_xlabel('Models')
            axes[0,0].set_ylabel('Score')
            axes[0,0].set_title('Sensitivity vs Benign Recall')
            axes[0,0].set_xticks(x_pos)
            axes[0,0].set_xticklabels(binary_df['Model'], rotation=45)
            axes[0,0].legend()
            axes[0,0].set_ylim(0, 1)
            
            axes[0,1].bar(binary_df['Model'], binary_df['Overall_Accuracy'], color='skyblue', alpha=0.8)
            axes[0,1].set_title('Overall Accuracy')
            axes[0,1].set_ylabel('Accuracy')
            axes[0,1].tick_params(axis='x', rotation=45)
            axes[0,1].set_ylim(0, 1)
            
            axes[1,0].bar([p - width/2 for p in x_pos], binary_df['Mean_F1_Score'], 
                         width, label='F1 Score', alpha=0.8)
            axes[1,0].bar([p + width/2 for p in x_pos], binary_df['Mean_Precision'], 
                         width, label='Precision', alpha=0.8)
            axes[1,0].set_xlabel('Models')
            axes[1,0].set_ylabel('Score')
            axes[1,0].set_title('F1 Score vs Precision')
            axes[1,0].set_xticks(x_pos)
            axes[1,0].set_xticklabels(binary_df['Model'], rotation=45)
            axes[1,0].legend()
            axes[1,0].set_ylim(0, 1)
            
            # Support distribution
            support_data = []
            first_metric = dataset_metrics[0]
            for class_metric in first_metric['class_metrics']:
                support_data.append({
                    'Class': class_metric['class'],
                    'Support': class_metric.get('support', 0)
                })
            
            support_df = pd.DataFrame(support_data)
            axes[1,1].bar(support_df['Class'], support_df['Support'], color='lightcoral', alpha=0.8)
            axes[1,1].set_title('Class Distribution (Support)')
            axes[1,1].set_ylabel('Number of Samples')
            axes[1,1].tick_params(axis='x', rotation=45)
            
        elif classification_type == 'multiclass':
            # MULTICLASS CLASSIFICATION (APTOS)
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle(f'{dataset} - Multiclass Classification Performance Analysis (One-vs-Rest)', fontsize=16)
            
            # Prepare multiclass data
            class_data = []
            for metric in dataset_metrics:
                for class_metric in metric['class_metrics']:
                    class_data.append({
                        'Model': metric['model'],
                        'Class': class_metric['class'],
                        'Per_Class_Accuracy': class_metric.get('per_class_accuracy', 0),  # One-vs-rest accuracy
                        'F1_Score': class_metric.get('f1_score', 0),
                        'Recall': class_metric.get('recall', 0),   # Class sensitivity
                        'Precision': class_metric.get('precision', 0),
                        'Support': class_metric.get('support', 0)
                    })
            
            class_df = pd.DataFrame(class_data)
            
            # Per-class one-vs-rest accuracy
            sns.barplot(data=class_df, x='Class', y='Per_Class_Accuracy', hue='Model', ax=axes[0,0])
            axes[0,0].set_title('Per-Class Accuracy (One-vs-Rest)')
            axes[0,0].set_ylabel('Accuracy')
            axes[0,0].tick_params(axis='x', rotation=45)
            
            # Per-class F1 Score  
            sns.barplot(data=class_df, x='Class', y='F1_Score', hue='Model', ax=axes[0,1])
            axes[0,1].set_title('Per-Class F1 Score')
            axes[0,1].tick_params(axis='x', rotation=45)
            
            # Per-class Recall (Sensitivity)
            sns.barplot(data=class_df, x='Class', y='Recall', hue='Model', ax=axes[1,0])
            axes[1,0].set_title('Per-Class Recall (Sensitivity)')
            axes[1,0].tick_params(axis='x', rotation=45)
            
            # Support distribution
            support_df = class_df.drop_duplicates(['Class', 'Support'])
            sns.barplot(data=support_df, x='Class', y='Support', ax=axes[1,1], color='skyblue')
            axes[1,1].set_title('Class Distribution (Support)')
            axes[1,1].tick_params(axis='x', rotation=45)
            
        elif classification_type == 'multilabel':
            # MULTILABEL CLASSIFICATION (CheXpert)  
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle(f'{dataset} - Multilabel Classification Performance Analysis', fontsize=16)
            
            # Prepare multilabel data
            label_data = []
            for metric in dataset_metrics:
                for class_metric in metric['class_metrics']:
                    label_data.append({
                        'Model': metric['model'],
                        'Label': class_metric['class'],
                        'Per_Label_Accuracy': class_metric.get('per_class_accuracy', 0),  # Label-wise accuracy
                        'F1_Score': class_metric.get('f1_score', 0),
                        'Recall': class_metric.get('recall', 0),       # Label sensitivity
                        'Precision': class_metric.get('precision', 0), # Label precision
                        'Support': class_metric.get('support', 0)
                    })
            
            label_df = pd.DataFrame(label_data)
            
            # Per-label accuracy
            sns.barplot(data=label_df, x='Label', y='Per_Label_Accuracy', hue='Model', ax=axes[0,0])
            axes[0,0].set_title('Per-Label Accuracy')
            axes[0,0].set_ylabel('Accuracy')
            axes[0,0].tick_params(axis='x', rotation=45)
            
            # Per-label F1 Score
            sns.barplot(data=label_df, x='Label', y='F1_Score', hue='Model', ax=axes[0,1])
            axes[0,1].set_title('Per-Label F1 Score')
            axes[0,1].tick_params(axis='x', rotation=45)
            
            # Per-label Recall (Sensitivity)
            sns.barplot(data=label_df, x='Label', y='Recall', hue='Model', ax=axes[1,0])
            axes[1,0].set_title('Per-Label Recall (Sensitivity)')
            axes[1,0].tick_params(axis='x', rotation=45)
            
            # Support distribution (number of positive samples per label)
            support_df = label_df.drop_duplicates(['Label', 'Support'])
            sns.barplot(data=support_df, x='Label', y='Support', ax=axes[1,1], color='skyblue')
            axes[1,1].set_title('Label Distribution (Positive Samples)')
            axes[1,1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f'per_class_analysis_{dataset}.png'), 
                    dpi=300, bbox_inches='tight')
        plt.show()

def generate_ranking_tables(metrics_summary):
    """Generate ranking tables for each dataset - handles all classification types"""
    
    ranking_results = {}
    
    for dataset in DATASETS.keys():
        dataset_metrics = [m for m in metrics_summary if m['dataset'] == dataset]
        
        if not dataset_metrics:
            continue
            
        # Create ranking DataFrame with proper column names based on classification type
        ranking_data = []
        dataset_type = DATASETS[dataset]['type']
        
        for metric in dataset_metrics:
            if dataset_type == 'binary':
                # Binary classification: use mean class recall (balanced accuracy)
                class_metric_name = 'Mean_Class_Recall'
                class_metric_value = metric.get('mean_class_recall', 0)
            else:
                # Multiclass and multilabel: use mean class accuracy
                class_metric_name = 'Mean_Class_Accuracy'  
                class_metric_value = metric.get('mean_class_accuracy', 0)
                
            ranking_data.append({
                'Model': metric['model'],
                'Overall_Accuracy': metric['overall_accuracy'],
                'Mean_F1_Score': metric['mean_f1_score'],
                class_metric_name: class_metric_value
            })
        
        ranking_df = pd.DataFrame(ranking_data)
        ranking_df = ranking_df.sort_values('Overall_Accuracy', ascending=False)
        ranking_df['Rank'] = range(1, len(ranking_df) + 1)
        
        # Reorder columns dynamically
        columns = ['Rank', 'Model', 'Overall_Accuracy', 'Mean_F1_Score', class_metric_name]
        ranking_df = ranking_df[columns]
        
        ranking_results[dataset] = ranking_df
        
        print(f"\n{'='*50}")
        print(f"{dataset} Model Rankings ({dataset_type.upper()} CLASSIFICATION)")
        print(f"{'='*50}")
        print(ranking_df.to_string(index=False, float_format='%.4f'))
    
    return ranking_results

def create_summary_report(metrics_summary, ranking_results):
    """Create a comprehensive summary report"""
    
    report_lines = []
    report_lines.append("MODEL COMPARISON ANALYSIS REPORT")
    report_lines.append("=" * 60)
    report_lines.append("")
    
    # Overall findings
    report_lines.append("EXECUTIVE SUMMARY")
    report_lines.append("-" * 40)
    
    for dataset in DATASETS.keys():
        if dataset in ranking_results:
            best_model = ranking_results[dataset].iloc[0]
            worst_model = ranking_results[dataset].iloc[-1]
            
            report_lines.append(f"\n{dataset}:")
            report_lines.append(f"  Best Model: {best_model['Model']} (Accuracy: {best_model['Overall_Accuracy']:.4f})")
            report_lines.append(f"  Worst Model: {worst_model['Model']} (Accuracy: {worst_model['Overall_Accuracy']:.4f})")
            report_lines.append(f"  Performance Gap: {best_model['Overall_Accuracy'] - worst_model['Overall_Accuracy']:.4f}")
    
    # Key insights
    report_lines.append("\n\nKEY INSIGHTS FOR RESEARCH REPORT")
    report_lines.append("-" * 40)
    
    # Find consistent top performers
    model_ranks = {}
    for dataset, df in ranking_results.items():
        for _, row in df.iterrows():
            if row['Model'] not in model_ranks:
                model_ranks[row['Model']] = []
            model_ranks[row['Model']].append(row['Rank'])
    
    avg_ranks = {model: np.mean(ranks) for model, ranks in model_ranks.items()}
    best_overall = min(avg_ranks, key=avg_ranks.get)
    
    report_lines.append(f"\n1. BEST OVERALL MODEL: {best_overall}")
    report_lines.append(f"   Average rank across datasets: {avg_ranks[best_overall]:.2f}")
    
    report_lines.append("\n2. MODEL SPECIALIZATION:")
    for dataset, df in ranking_results.items():
        specialist = df.iloc[0]['Model']
        report_lines.append(f"   {dataset}: {specialist} performs best")
    
    # Save report
    report_text = "\n".join(report_lines)
    with open(os.path.join(OUTPUT_DIR, 'model_comparison_report.txt'), 'w') as f:
        f.write(report_text)
    
    print("\n" + report_text)
    
    return report_text

def main():
    """Main analysis pipeline"""
    ensure_output_dir()
    
    print("Loading model results...")
    results = load_results()
    
    print("\nCalculating comprehensive metrics...")
    metrics_summary = calculate_comprehensive_metrics(results)
    
    print("\nCreating comparison visualizations...")
    create_overall_comparison_plots(metrics_summary)
    
    print("\nGenerating per-class analysis...")
    create_per_class_analysis(metrics_summary)
    
    print("\nGenerating ranking tables...")
    ranking_results = generate_ranking_tables(metrics_summary)
    
    print("\nCreating summary report...")
    create_summary_report(metrics_summary, ranking_results)
    
    print(f"\nAnalysis complete! Results saved to: {OUTPUT_DIR}")
    print("\nFiles generated:")
    print("- overall_model_comparison.png")
    print("- per_class_analysis_[dataset].png (for each dataset)")
    print("- model_comparison_report.txt")
    print("- rankings_[dataset].csv (for each dataset)")

if __name__ == "__main__":
    main()