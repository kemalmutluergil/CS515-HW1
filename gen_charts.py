import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Create plots directory
os.makedirs('plots', exist_ok=True)

# 1. Load the new CSV data
df = pd.read_csv('sweep_results2.csv')

# --- PLOT 1: Training vs Validation Loss Curve (from run2.log) ---
def get_loss_from_log(log_path, target_experiment="lr=0.001 sched=reduce_on_plateau"):
    """
    Parses the log file to extract epoch-by-epoch loss for a specific experiment.
    Fallback to the first experiment found if the target isn't explicitly matched.
    """
    train_loss, val_loss = [], []
    in_target_block = True  # Default to True in case there is no "Experiment:" header
    
    with open(log_path, 'r') as f:
        for line in f:
            if "Experiment:" in line:
                if target_experiment in line:
                    in_target_block = True
                    # Reset arrays in case we hit a duplicate or similar naming
                    train_loss, val_loss = [], []
                elif len(train_loss) > 0:
                    # We have our data and just hit the next experiment block. Stop parsing.
                    break
                else:
                    in_target_block = False
                    
            if in_target_block:
                train_match = re.search(r"Train loss:\s+([0-9.]+)", line)
                val_match = re.search(r"Val\s+loss:\s+([0-9.]+)", line)
                
                if train_match:
                    train_loss.append(float(train_match.group(1)))
                if val_match:
                    val_loss.append(float(val_match.group(1)))
                    
    return train_loss, val_loss

# Extract the loss arrays dynamically from your new log file
# NOTE: Change the target_experiment string if your baseline label differs!
train_loss, val_loss = get_loss_from_log('run2.log', target_experiment="lr=0.001 sched=reduce_on_plateau")

# If the log parser failed to find it, fallback to default to prevent crashing
if not train_loss:
    print("Warning: Could not extract loss from run2.log. Plotting might fail.")

# Dynamically set the epochs based on how many were extracted
epochs = list(range(1, len(train_loss) + 1))

plt.figure(figsize=(8, 5))
plt.plot(epochs, train_loss, label='Training Loss', marker='o')
plt.plot(epochs, val_loss, label='Validation Loss', marker='s')
plt.title('Training and Validation Loss Over Epochs (Baseline)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(epochs)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('plots/1_loss_curve.png', bbox_inches='tight')
plt.close()

# --- PLOT 2: Architecture Heatmap (Depth vs Width) ---
# Filter for architecture sweep
arch_df = df[df['sweep'] == 'B_architecture'].copy()
# Extract depth and width from labels (e.g., 'depth=1 width=64')
arch_df['Depth'] = arch_df['label'].str.extract(r'depth=(\d+)').astype(int)
arch_df['Width'] = arch_df['label'].str.extract(r'width=(\d+)').astype(int)

# Pivot table for heatmap
heatmap_data = arch_df.pivot(index='Depth', columns='Width', values='test_acc')

plt.figure(figsize=(8, 6))
sns.heatmap(heatmap_data, annot=True, fmt=".4f", cmap="viridis")
plt.title('Test Accuracy: Network Depth vs. Width')
plt.savefig('plots/2_architecture_heatmap.png', bbox_inches='tight')
plt.close()

# --- PLOT 3 & 4: Activations and Dropout ---
act_df = df[df['sweep'] == 'C_activations']
drop_df = df[df['sweep'] == 'D_dropout']

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.barplot(data=act_df, x='label', y='test_acc', ax=axes[0], palette='Set2')
axes[0].set_title('Impact of Activation Functions')
axes[0].set_ylim(0.95, 1.0)
axes[0].set_xticklabels(['ReLU', 'GELU'])

sns.barplot(data=drop_df, x='label', y='test_acc', ax=axes[1], palette='Set3')
axes[1].set_title('Impact of Dropout Ratio')
axes[1].set_ylim(0.95, 1.0)
axes[1].set_xticklabels(['0.0', '0.2', '0.5'])
plt.savefig('plots/3_activations_dropout.png', bbox_inches='tight')
plt.close()

# --- PLOT 5: Batch Normalization ---
bn_df = df[df['sweep'] == 'E_batchnorm']

plt.figure(figsize=(8, 5))
sns.barplot(data=bn_df, x='label', y='test_acc', palette='coolwarm')
plt.title('Impact of Batch Normalization Placement')
plt.ylim(0.95, 1.0)
plt.xticks(ticks=[0, 1, 2], labels=['No BN', 'BN Before Act', 'BN After Act'])
plt.ylabel('Test Accuracy')
plt.savefig('plots/4_batchnorm_impact.png', bbox_inches='tight')
plt.close()

# --- PLOT 6: Regularization (L1 vs L2) ---
reg_df = df[df['sweep'] == 'F_regularization'].copy()
# Separate baseline and regularized runs
baseline_reg = reg_df[reg_df['label'] == 'reg=none coeff=0']['test_acc'].values[0]
reg_runs = reg_df[reg_df['label'] != 'reg=none coeff=0'].copy()

# Extract type and coefficient
reg_runs['Type'] = reg_runs['label'].str.extract(r'reg=(l1|l2)')
reg_runs['Coefficient'] = reg_runs['label'].str.extract(r'coeff=([\d\.e-]+)').astype(float)

plt.figure(figsize=(8, 5))
sns.lineplot(data=reg_runs, x='Coefficient', y='test_acc', hue='Type', marker='o')
plt.axhline(baseline_reg, color='r', linestyle='--', label='Baseline (No Reg)')
plt.xscale('log')
plt.title('Impact of L1 vs L2 Regularization')
plt.ylabel('Test Accuracy')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig('plots/5_regularization_impact.png', bbox_inches='tight')
plt.close()

print("All plots generated successfully in the 'plots' directory.")