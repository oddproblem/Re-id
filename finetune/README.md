# ArcFace Fine-Tuning Module

Fine-tunes the pretrained ArcFace (w600k_r50) recognition backbone on domain-specific surveillance face data to improve Re-ID accuracy.

## Architecture

- **Backbone**: ResNet50 (49 conv layers total)
- **Unfrozen**: Last 2 residual blocks (16 layers) — `layer3` and `layer4`
- **Frozen**: First 33 layers (stem + `layer1` + `layer2`) to preserve low-level features
- **Head**: ArcFace margin head (margin=0.5, scale=64)
- **Embedding**: 512-dim L2-normalized

## Hyperparameters

| Parameter        | Value              |
|------------------|--------------------|
| Optimizer        | AdamW              |
| Learning Rate    | 3e-4               |
| Weight Decay     | 5e-4               |
| Scheduler        | CosineAnnealingLR  |
| Epochs           | 12                 |
| Batch Size       | 32                 |
| Early Stopping   | patience=3         |
| Augmentation     | RandAugment + HFlip + ColorJitter |

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run fine-tuning
python train.py --data_dir ../data/crops --epochs 12 --lr 3e-4

# Evaluate on validation set
python evaluate.py --model_path checkpoints/best_model.pth

# Export fine-tuned model for inference
python export_model.py --checkpoint checkpoints/best_model.pth --output ../ml/weights/
```

## Directory Structure

```
finetune/
├── README.md
├── requirements.txt
├── config.py          # Training configuration
├── dataset.py         # Face crop dataset loader
├── arcface_head.py    # ArcFace margin loss head
├── train.py           # Main training script
├── evaluate.py        # Evaluation & metrics
├── export_model.py    # Export for deployment
└── checkpoints/       # Saved model weights
```
