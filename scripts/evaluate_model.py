"""
Model Evaluation and Analysis Tools
Generate comprehensive performance reports and visualizations
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve
)
from sklearn.preprocessing import label_binarize
import json

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from config import EMOTION_LABELS, MODELS_DIR
from inference import EmotionPredictor


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=list(EMOTION_LABELS.values()),
                yticklabels=list(EMOTION_LABELS.values()))
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Confusion matrix saved: {save_path}")
    
    plt.close()


def plot_roc_curves(y_true, y_pred_proba, save_path=None):
    """Plot ROC curves for each emotion"""
    # Binarize labels
    y_true_bin = label_binarize(y_true, classes=list(range(len(EMOTION_LABELS))))
    
    plt.figure(figsize=(12, 8))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
    
    for i, (emotion_id, emotion_name) in enumerate(EMOTION_LABELS.items()):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color=colors[i], lw=2,
                label=f'{emotion_name} (AUC = {roc_auc:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Multi-Class', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ ROC curves saved: {save_path}")
    
    plt.close()


def plot_per_emotion_accuracy(y_true, y_pred, save_path=None):
    """Plot per-emotion accuracy bar chart"""
    accuracies = []
    
    for emotion_id in range(len(EMOTION_LABELS)):
        mask = np.array(y_true) == emotion_id
        if np.sum(mask) > 0:
            correct = np.sum((np.array(y_pred)[mask]) == emotion_id)
            accuracy = correct / np.sum(mask)
            accuracies.append(accuracy)
        else:
            accuracies.append(0)
    
    plt.figure(figsize=(10, 6))
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
    bars = plt.bar(list(EMOTION_LABELS.values()), accuracies, color=colors, alpha=0.8)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.1%}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.ylim([0, 1.0])
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Per-Emotion Accuracy', fontsize=16, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Per-emotion accuracy saved: {save_path}")
    
    plt.close()


def evaluate_model(test_images, test_labels, model_path=None, output_dir=None):
    """
    Comprehensive model evaluation
    
    Args:
        test_images: list of image paths
        test_labels: list of true labels
        model_path: path to model (optional)
        output_dir: directory to save reports
    
    Returns:
        results: dict with evaluation metrics
    """
    print("=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)
    
    # Load predictor
    predictor = EmotionPredictor(model_path=model_path) if model_path else EmotionPredictor()
    
    # Make predictions
    print(f"\nEvaluating on {len(test_images)} images...")
    y_pred = []
    y_pred_proba = []
    
    from tqdm import tqdm
    for img_path in tqdm(test_images, desc="Predicting"):
        result = predictor.predict(img_path, return_all_probabilities=True)
        y_pred.append(result['predicted_class'])
        
        # Get probabilities in order
        probs = [result['all_probabilities'][EMOTION_LABELS[i]] for i in range(len(EMOTION_LABELS))]
        y_pred_proba.append(probs)
    
    y_pred_proba = np.array(y_pred_proba)
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    accuracy = accuracy_score(test_labels, y_pred)
    precision = precision_score(test_labels, y_pred, average='weighted', zero_division=0)
    recall = recall_score(test_labels, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(test_labels, y_pred, average='weighted', zero_division=0)
    
    # Print results
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    print(f"\nOverall Metrics:")
    print(f"  Accuracy:  {accuracy:.2%}")
    print(f"  Precision: {precision:.2%}")
    print(f"  Recall:    {recall:.2%}")
    print(f"  F1-Score:  {f1:.2%}")
    
    print(f"\nClassification Report:")
    print(classification_report(test_labels, y_pred, 
                                target_names=list(EMOTION_LABELS.values()),
                                zero_division=0))
    
    # Generate visualizations
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
        print("\nGenerating visualizations...")
        plot_confusion_matrix(test_labels, y_pred, 
                            os.path.join(output_dir, 'confusion_matrix.png'))
        plot_roc_curves(test_labels, y_pred_proba,
                       os.path.join(output_dir, 'roc_curves.png'))
        plot_per_emotion_accuracy(test_labels, y_pred,
                                  os.path.join(output_dir, 'per_emotion_accuracy.png'))
        
        # Save results to JSON
        results = {
            'overall_metrics': {
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1)
            },
            'per_emotion_metrics': {}
        }
        
        for emotion_id, emotion_name in EMOTION_LABELS.items():
            mask = np.array(test_labels) == emotion_id
            if np.sum(mask) > 0:
                correct = np.sum((np.array(y_pred)[mask]) == emotion_id)
                results['per_emotion_metrics'][emotion_name] = {
                    'accuracy': float(correct / np.sum(mask)),
                    'samples': int(np.sum(mask))
                }
        
        results_path = os.path.join(output_dir, 'evaluation_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"✓ Results saved: {results_path}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate trained model')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to dataset_info.json')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model file')
    parser.add_argument('--output', type=str, default='../evaluation',
                       help='Output directory for reports')
    
    args = parser.parse_args()
    
    # Load dataset info
    with open(args.dataset, 'r') as f:
        dataset_info = json.load(f)
    
    # Use test split (last 10%)
    from src.dataset_loader import split_dataset
    splits = split_dataset(dataset_info['image_paths'], dataset_info['labels'])
    
    # Evaluate
    results = evaluate_model(
        splits['test']['images'],
        splits['test']['labels'],
        model_path=args.model,
        output_dir=args.output
    )
    
    print("\n✓ Evaluation complete!")
    print(f"  Reports saved to: {args.output}")
