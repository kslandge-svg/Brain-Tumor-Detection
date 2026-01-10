import torch
import torch.nn as nn
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os
import tkinter as tk
from tkinter import filedialog
import sys
try:
    from scipy.stats import pearsonr
except ImportError:
    pearsonr = None

# ==========================================
# 1. DEFINE MODEL ARCHITECTURE
# (Must match training script exactly)
# ==========================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.conv(x)

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.d1 = DoubleConv(1, 64)
        self.d2 = DoubleConv(64, 128)
        self.d3 = DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.u2 = DoubleConv(128 + 256, 128)
        self.u3 = DoubleConv(64 + 128, 64)
        self.final = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        c1 = self.d1(x)
        p1 = self.pool(c1)
        c2 = self.d2(p1)
        p2 = self.pool(c2)
        c3 = self.d3(p2)
        up1 = self.upsample(c3)
        if up1.shape != c2.shape:
            up1 = torch.nn.functional.interpolate(up1, size=c2.shape[2:])
        merge1 = torch.cat([up1, c2], dim=1)
        c4 = self.u2(merge1)
        up2 = self.upsample(c4)
        if up2.shape != c1.shape:
            up2 = torch.nn.functional.interpolate(up2, size=c1.shape[2:])
        merge2 = torch.cat([up2, c1], dim=1)
        c5 = self.u3(merge2)
        return torch.sigmoid(self.final(c5))

# ==========================================
# 2. METRIC HELPERS
# ==========================================

def calculate_metrics(pred_bin, target):
    # Flatten
    p = pred_bin.flatten()
    t = target.flatten()
    
    tp = (p * t).sum().item()
    fp = (p * (1 - t)).sum().item()
    fn = ((1 - p) * t).sum().item()
    tn = ((1 - p) * (1 - t)).sum().item()
    
    epsilon = 1e-8
    dice = (2. * tp + epsilon) / (2. * tp + fp + fn + epsilon)
    iou = (tp + epsilon) / (tp + fp + fn + epsilon)
    sensitivity = (tp + epsilon) / (tp + fn + epsilon) # Recall
    specificity = (tn + epsilon) / (tn + fp + epsilon)
    
    return dice, iou, sensitivity, specificity

# ==========================================
# 3. PREDICTION LOGIC
# ==========================================

def predict_single_file():
    print("\n--- Brain Tumor AI Prediction & Analysis ---")
    
    # 1. Model Check
    model_filename = "best_braintumor_pytorch.pth"
    if not os.path.exists(model_filename):
        print(f"CRITICAL ERROR: Could not find '{model_filename}'.")
        input("Press Enter to exit...")
        return

    # 2. Open File Selection Dialog
    print("Please select a BraTS T2 MRI file (.nii or .nii.gz)...")
    root = tk.Tk()
    root.withdraw() 
    root.lift()
    root.attributes('-topmost', True)
    
    file_path = filedialog.askopenfilename(
        title="Select MRI File (T2)",
        filetypes=[("NIfTI files", "*.nii;*.nii.gz"), ("All files", "*.*")]
    )
    
    if not file_path:
        print("No file selected.")
        return

    # 3. Initialize Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = UNet().to(device)
    try:
        model.load_state_dict(torch.load(model_filename, map_location=device, weights_only=True))
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    model.eval()

    # 4. Load MRI
    print(f"Processing: {os.path.basename(file_path)}")
    try:
        mri = nib.load(file_path).get_fdata()
    except Exception as e:
        print(f"Error reading MRI: {e}")
        return

    # 5. Try to Find Ground Truth Mask (Auto-detection)
    seg_path_guess_1 = file_path.replace('t2', 'seg')
    seg_path_guess_2 = file_path.replace('T2', 'seg') 
    
    mask = None
    if os.path.exists(seg_path_guess_1) and seg_path_guess_1 != file_path:
        print(f"✅ Found corresponding segmentation mask: {os.path.basename(seg_path_guess_1)}")
        mask = nib.load(seg_path_guess_1).get_fdata()
    elif os.path.exists(seg_path_guess_2) and seg_path_guess_2 != file_path:
        print(f"✅ Found corresponding segmentation mask: {os.path.basename(seg_path_guess_2)}")
        mask = nib.load(seg_path_guess_2).get_fdata()
    else:
        print("⚠️ No matching segmentation mask found. Graphs will be limited.")

    # 6. Prepare Whole Volume for Analysis
    print("Analyzing entire MRI volume...")
    
    # Normalize Volume
    vol_norm = (mri - np.min(mri)) / (np.max(mri) - np.min(mri) + 1e-8)
    
    # Resize whole volume for model (Slice by slice or batch)
    # Target shape: (Depth, 1, 128, 128)
    t_vol = torch.tensor(vol_norm, dtype=torch.float32).permute(2, 0, 1).unsqueeze(1)
    t_vol = torch.nn.functional.interpolate(t_vol, size=(128, 128), mode='bilinear', align_corners=False)
    t_vol = t_vol.to(device)
    
    # Run Prediction on Whole Volume
    with torch.no_grad():
        vol_pred = model(t_vol)
    
    vol_pred_bin = (vol_pred > 0.5).float().cpu().numpy()
    
    # 7. Select Best Slice for Visualization (Max Prediction Area)
    # We use prediction area to find the "worst" part of the tumor to show
    slice_areas = np.sum(vol_pred_bin, axis=(1, 2, 3))
    best_slice_idx = np.argmax(slice_areas)
    
    if slice_areas[best_slice_idx] == 0:
        # If no tumor predicted, fallback to center slice
        best_slice_idx = mri.shape[2] // 2
        print(f"No tumor detected. Showing center slice: {best_slice_idx}")
    else:
        print(f"Selected Slice: {best_slice_idx} (Largest predicted tumor area)")

    # Data for Plotting
    img_disp = t_vol[best_slice_idx, 0].cpu().numpy()
    pred_disp = vol_pred[best_slice_idx, 0].cpu().numpy()
    pred_bin_disp = vol_pred_bin[best_slice_idx, 0]
    
    mask_disp = None
    slice_metrics_text = ""
    
    # Arrays for Graphs
    graph_dice_scores = []
    graph_gt_areas = []
    graph_pred_areas = []
    global_metrics = {}

    if mask is not None:
        # Resize mask volume to 128x128
        t_mask_vol = torch.tensor(mask, dtype=torch.float32).permute(2, 0, 1).unsqueeze(1)
        t_mask_vol = torch.nn.functional.interpolate(t_mask_vol, size=(128, 128), mode='nearest')
        mask_vol_np = t_mask_vol.cpu().numpy()
        
        mask_disp = mask_vol_np[best_slice_idx, 0]
        
        # Calculate Metrics for the specific slice displayed
        d, i, s, sp = calculate_metrics(pred_bin_disp, mask_disp)
        slice_metrics_text = f"Slice Dice: {d:.2f} | IoU: {i:.2f}"
        
        # Calculate Metrics for Graphs (Per Slice)
        print("Calculating volume statistics...")
        for z in range(mask_vol_np.shape[0]):
            gt_slice = mask_vol_np[z, 0]
            pred_slice = vol_pred_bin[z, 0]
            
            # Area Correlation
            graph_gt_areas.append(np.sum(gt_slice))
            graph_pred_areas.append(np.sum(pred_slice))
            
            # Dice per slice (Only valid if there is a tumor in GT)
            if np.sum(gt_slice) > 0:
                d_slice, _, _, _ = calculate_metrics(pred_slice, gt_slice)
                graph_dice_scores.append(d_slice)
            else:
                graph_dice_scores.append(0.0 if np.sum(pred_slice) > 0 else 1.0) # 1.0 if both empty (TN)
        
        # Global Metrics
        global_d, global_i, global_s, global_sp = calculate_metrics(vol_pred_bin, mask_vol_np)
        global_metrics = {'Dice': global_d, 'IoU': global_i, 'Sens': global_s, 'Spec': global_sp}
        
        # Calculate Correlation R
        if pearsonr:
            corr_r, _ = pearsonr(graph_gt_areas, graph_pred_areas)
        else:
            corr_r = 0.0

    # ==========================================
    # 8. DASHBOARD VISUALIZATION
    # ==========================================
    print("Generating Dashboard...")
    
    # Create a complex layout: 2 Rows. Top for Images, Bottom for Graphs.
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.2]) # Bottom row slightly taller
    
    # --- ROW 1: IMAGES ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img_disp, cmap='gray')
    ax1.set_title(f"MRI Slice {best_slice_idx}")
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 1])
    if mask_disp is not None:
        ax2.imshow(mask_disp, cmap='gray')
        ax2.set_title("Ground Truth Mask")
    else:
        ax2.text(0.5, 0.5, "No Mask Found", ha='center')
    ax2.axis('off')

    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(pred_disp, cmap='jet')
    ax3.set_title("AI Heatmap")
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    ax4 = fig.add_subplot(gs[0, 3])
    ax4.imshow(img_disp, cmap='gray')
    ax4.imshow(pred_bin_disp, cmap='autumn', alpha=0.5)
    ax4.set_title(f"Overlay\n{slice_metrics_text}")
    ax4.axis('off')

    # --- ROW 2: GRAPHS (Only if mask exists) ---
    if mask is not None:
        # Graph 1: Dice Score per Slice
        ax5 = fig.add_subplot(gs[1, 0:2]) # Span 2 columns
        ax5.plot(graph_dice_scores, color='purple', alpha=0.7, label='Dice Score')
        ax5.axvline(best_slice_idx, color='red', linestyle='--', label='Selected Slice')
        ax5.set_title("Detection Accuracy across MRI Depth (Slices)")
        ax5.set_xlabel("Slice Index (Depth)")
        ax5.set_ylabel("Dice Score")
        ax5.set_ylim(-0.05, 1.05)
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # Graph 2: Correlation Scatter
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.scatter(graph_gt_areas, graph_pred_areas, alpha=0.5, s=15, color='blue')
        max_val = max(max(graph_gt_areas), max(graph_pred_areas))
        ax6.plot([0, max_val], [0, max_val], 'r--', label='Perfect Fit')
        ax6.set_title(f"Tumor Area Correlation\nR = {corr_r:.3f}")
        ax6.set_xlabel("Real Tumor Area (px)")
        ax6.set_ylabel("Predicted Area (px)")
        ax6.grid(True, alpha=0.3)
        ax6.legend()

        # Graph 3: Global Metrics Bar Chart
        ax7 = fig.add_subplot(gs[1, 3])
        metrics_names = list(global_metrics.keys())
        metrics_vals = list(global_metrics.values())
        colors = ['green', 'orange', 'blue', 'teal']
        bars = ax7.bar(metrics_names, metrics_vals, color=colors)
        ax7.set_title("Overall Patient Metrics")
        ax7.set_ylim(0, 1.1)
        # Add values on top of bars
        for bar in bars:
            height = bar.get_height()
            ax7.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom')
    else:
        ax_err = fig.add_subplot(gs[1, :])
        ax_err.text(0.5, 0.5, "Ground Truth Mask not found.\nCannot generate Graphs (Dice, Correlation, Metrics).", 
                    ha='center', va='center', fontsize=14)
        ax_err.axis('off')

    plt.tight_layout()
    print("Displaying Dashboard...")
    plt.show()

if __name__ == "__main__":
    predict_single_file()
