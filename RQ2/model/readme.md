# RQ2: client model architecture

## What is tested
How attack success changes with the architecture of the split model. The attack is the baseline decoder attack (L0-L3, white-box, CIFAR-10 test images as auxiliary data). 

| `--arch` | Model | Client part at `--cutlayer 2` | Smashed data |
|---|---|---|---|
| `CifarResNet18` (baseline) | ResNet-18 | stem + first residual block | 64x32x32 |
| `vgg16_bn` | VGG-16 with batch norm (`vgg.py`) | first two conv layers | 64x32x32 |
| `MobileNet` | MobileNetV2 (`mobilenet.py`) | stem + first inverted residual block | 16x32x32 |

`--cutlayer` counts differently in each architecture, so the same number is not the same depth.

## How to run
Run from this folder. The model has to be **retrained** for every architecture.

```bash
python main_MIA.py --arch vgg16_bn --random_seed 123        # training
python main_test_MIA.py --arch vgg16_bn --random_seed 123   # attack with L0-L3
```

## How it will be run
**Status: not run yet** 

- **Architectures:** `vgg16_bn`, `MobileNet`; ResNet-18 is taken from the baseline.
- **Seeds:** 123-127. **Cut:** 2 (default).
- **Training:** 200 epochs, batch size 128, lr 0.05, 5 clients, CIFAR-10.
- **Attack:** 50 epochs, Adam, lr 1e-3, MSE loss.

## Target images
`targets/train_cifar10_client0_n10000_*`, copied from the baseline: 10,000 CIFAR-10 training images. 

## Logs and outputs
Created by the first run. `<run>` = `saves/baseline/<arch>_cut<cut>_V1_epoch_5c_cifar10_seed<seed>`

| What | Where |
|---|---|
| Main log (training and attack summary) | `<run>/MIA.log` |
| Log of one attack | `<run>/MIA_attack_1to0_<decoder>_seed<seed>/attack.log` |
| All scores | `saves/baseline/attack_results.csv` |
| Reconstructed images | `<run>/MIA_attack_1to0_<decoder>_seed<seed>/test/50/` |

`inp_*.jpg` is the original, `out_*.jpg` its reconstruction; target image `i` (from 0) is number `32 * (i + 1)`.
