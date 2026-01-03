import matplotlib.pyplot as plt
import json

# Load training history
with open('outputs/results/biovil_history.json') as f:
    history = json.load(f)

plt.figure(figsize=(15, 4))

# Plot 1: Loss curves
plt.subplot(1, 3, 1)
plt.plot(history['train_loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training & Validation Loss')
plt.legend()
plt.grid(True)

# Plot 2: Component losses
plt.subplot(1, 3, 2)
plt.plot(history['loss_ga'], label='Global Alignment Loss')
plt.plot(history['loss_mlm'], label='MLM Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Components')
plt.legend()
plt.grid(True)

# Plot 3: Ratio
plt.subplot(1, 3, 3)
plt.plot([g/m if m > 0 else 0 for g, m in zip(history['loss_ga'], history['loss_mlm'])], 
         label='GA / MLM Ratio')
plt.xlabel('Epoch')
plt.ylabel('Ratio')
plt.title('Loss Ratio Over Time')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('outputs/visualizations/training_curves.png', dpi=300)
plt.show()

print("✅ Training curves saved")
