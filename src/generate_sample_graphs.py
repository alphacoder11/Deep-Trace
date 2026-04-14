import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def generate_sample_graphs():
    """Generate sample evaluation graphs for demonstration."""
    print("Generating sample evaluation graphs...")
    
    # Create model directory
    os.makedirs('model', exist_ok=True)
    
    # Set style
    plt.style.use("dark_background")
    
    # 1. Confusion Matrix
    plt.figure(figsize=(4, 3))
    cm = np.array([[85, 15], [12, 88]])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['FAKE', 'REAL'], yticklabels=['FAKE', 'REAL'],
                square=True, cbar_kws={'shrink': 0.8},
                annot_kws={'size': 14, 'weight': 'bold'})
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    
    # Add TP, TN, FP, FN annotations
    plt.text(0.5, -0.15, f'TN: {cm[0,0]}', ha='center', transform=plt.gca().transAxes, fontsize=10)
    plt.text(0.5, -0.25, f'FP: {cm[0,1]}', ha='center', transform=plt.gca().transAxes, fontsize=10)
    plt.text(1.5, -0.15, f'FN: {cm[1,0]}', ha='center', transform=plt.gca().transAxes, fontsize=10)
    plt.text(1.5, -0.25, f'TP: {cm[1,1]}', ha='center', transform=plt.gca().transAxes, fontsize=10)
    
    plt.tight_layout()
    plt.savefig('model/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Confusion matrix saved")
    
    # 2. ROC Curve
    plt.figure(figsize=(5, 4))
    fpr = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    tpr = np.array([0, 0.6, 0.75, 0.82, 0.87, 0.90, 0.92, 0.94, 0.96, 0.98, 1.0])
    roc_auc = 0.92
    
    plt.plot(fpr, tpr, color='#00d4ff', linewidth=3, 
             label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=2, 
             label='Random Classifier')
    plt.fill_between(fpr, tpr, alpha=0.3, color='#00d4ff')
    
    # Add key points
    plt.scatter([0], [0], color='red', s=100, zorder=5, label='Origin (0,0)')
    plt.scatter([1], [1], color='green', s=100, zorder=5, label='Perfect (1,1)')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve', fontsize=14, fontweight='bold', pad=20)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('model/roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ ROC curve saved")
    
    # 3. Training History
    epochs = range(1, 11)
    acc = [0.65, 0.72, 0.78, 0.82, 0.85, 0.87, 0.89, 0.90, 0.91, 0.92]
    val_acc = [0.62, 0.70, 0.75, 0.79, 0.82, 0.84, 0.85, 0.86, 0.87, 0.88]
    loss = [0.65, 0.55, 0.45, 0.38, 0.32, 0.28, 0.24, 0.21, 0.19, 0.17]
    val_loss = [0.68, 0.58, 0.48, 0.41, 0.35, 0.31, 0.28, 0.25, 0.23, 0.21]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))
    
    # Accuracy plot
    ax1.plot(epochs, acc, '#00d4ff', linewidth=2.5, label='Training Accuracy')
    ax1.plot(epochs, val_acc, '#ff6b6b', linewidth=2.5, label='Validation Accuracy')
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Accuracy', fontsize=11)
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])
    
    # Loss plot
    ax2.plot(epochs, loss, '#00d4ff', linewidth=2.5, label='Training Loss')
    ax2.plot(epochs, val_loss, '#ff6b6b', linewidth=2.5, label='Validation Loss')
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Loss', fontsize=11)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model/training_history.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Training history saved")
    
    # 4. Class Distribution
    plt.figure(figsize=(5, 3))
    class_counts = {'FAKE': 100, 'REAL': 100}
    colors = ['#e74c3c', '#2ecc71']
    bars = plt.bar(class_counts.keys(), class_counts.values(), 
                  color=colors, alpha=0.8, edgecolor='black', linewidth=1)
    
    for bar, count in zip(bars, class_counts.values()):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                str(count), ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.title('Test Set Class Distribution', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Number of Samples', fontsize=12)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('model/class_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Class distribution saved")
    
    print("\n✅ All sample graphs generated successfully!")
    print("Graphs saved in model/ directory")

if __name__ == "__main__":
    generate_sample_graphs()
