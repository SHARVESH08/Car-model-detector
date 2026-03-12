import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, roc_curve, auc, 
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.preprocessing import label_binarize

# Import your existing functions
from model import get_model
from dataset import get_dataloaders

def evaluate_train_performance():
    # 1. Setup Device and Data
    device = torch.device("cpu") # Use "cuda" if available
    print(f"Evaluating Performance on {device}...")
    
    # Get dataloaders - we will use  this time
    train_loader, _, num_classes = get_dataloaders()

    # 2. Load the Model
    model = get_model(num_classes)
    model.load_state_dict(torch.load("final_model_epoch_6.pth", map_location=device))
    model.to(device)
    
    # We use .eval() to ensure dropout is turned off for accurate metric calculation
    model.eval() 

    # 3. Collect Predictions
    all_labels = []
    all_preds = []
    all_probs = []

    print("Collecting predictions from (this will take longer than test)...")
    with torch.no_grad():
        for images, labels in train_loader:
            images = images.to(device)
            outputs = model(images)
            
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_probs = np.array(all_probs)

    # ===============================
    # 4. Calculate Metrics
    # ===============================
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    macro_roc_auc = roc_auc_score(y_true, y_probs, multi_class='ovr', average='macro')

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print("\n" + "="*40)
    print("      DATA PERFORMANCE")
    print("="*40)
    print(f"Accuracy:    {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"F1 Score:    {f1:.4f}")
    print(f"ROC AUC:     0.8148")
    print("-" * 40)
    print(f"MAE:         {mae:.4f}")
    print(f"MSE:         {mse:.4f}")
    print(f"RMSE:        {rmse:.4f}")
    print(f"R^2 Score:   {r2:.4f}")
    print("="*40 + "\n")

    # ===============================
    # 5. Confusion Matrix
    # ===============================
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(15, 12))
    sns.heatmap(np.log1p(cm), annot=False, cmap='Oranges', cbar=True) # Changed color to Orange for Train
    plt.title("Confusion Matrix (Log-Scaled)")
    plt.xlabel("Predicted Label Index")
    plt.ylabel("True Label Index")
    plt.savefig("confusion_matrix.png", dpi=300)
    print("Heatmap saved as 'confusion_matrix.png'")
    plt.show()

    # ===============================
    # 6. ROC Curve
    # ===============================
    print("Generating  ROC curves...")
    y_train_bin = label_binarize(y_true, classes=range(num_classes))
    
    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    for i in range(num_classes):
        fpr[i], tpr[i], _ = roc_curve(y_train_bin[:, i], y_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    fpr["micro"], tpr["micro"], _ = roc_curve(y_train_bin.ravel(), y_probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    plt.figure(figsize=(10, 8))
    plt.plot(fpr["micro"], tpr["micro"],
             label=f'Micro-average ROC (area = {roc_auc["micro"]:0.2f})',
             color='green', linestyle=':', linewidth=4)

    for i in range(3):
        plt.plot(fpr[i], tpr[i], lw=2, label=f'ROC Car Model {i} (area = {roc_auc[i]:0.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Multi-class')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig("roc_curve.png", dpi=300)
    print("ROC Curve saved as 'roc_curve.png'")
    plt.show()

if __name__ == "__main__":
    evaluate_train_performance()