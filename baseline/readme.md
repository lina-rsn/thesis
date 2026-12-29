# Baseline (literature baseline B)

## What is tested
The reference point for RQ1 and RQ2: a reconstruction attack under the assumptions most common in the literature. Every other experiment changes one factor and is compared with these results.

- **Victim:** SplitFed V1, 5 clients, IID CIFAR-10, ResNet-18 cut after the stem and first residual block (`cutlayer 2`, smashed data 64x32x32), no defence.
- **Adversary:** colluding main and federated server, i.e. smashed data plus white-box access to the client model. It passes the 10,000 CIFAR-10 test images (auxiliary data) through the client model, trains a decoder on the resulting pairs, and inverts the smashed data of client 0.
- **Decoders:** L0 `conv_normN0C16`, L1 `res_normN0C16`, L2 `res_normN2C32`, L3 `res_normN4C64`.
- **Metrics:** MSE, SSIM, PSNR, FID. 

Code based on [ResSFL](https://github.com/zlijingtao/ResSFL).

## How to run
Run from this folder.

```bash
python target_image_set.py                  # once; stops if the target set already exists
python main_MIA.py --random_seed 123        # training
python main_test_MIA.py --random_seed 123   # attack with L0-L3 on the epoch-200 checkpoint
```

## How it was run
| | Setting |
|---|---|
| Seeds | 123, 124, 125, 126, 127 |
| Training | 200 epochs, batch size 128, lr 0.05, cut 2 |
| Attack | decoder trained for 50 epochs, Adam, lr 1e-3, MSE loss |
| Duration | training about 3 h 20 min per seed ; attack about 1 h 5 min per decoder |

## Target images
`targets/train_cifar10_client0_n10000_*`: 10,000 CIFAR-10 training images, the same for all seeds: the images of client 0 under the split with `split_seed` 123. 

## Logs and outputs
`<run>` = `saves/baseline/CifarResNet18_cut2_V1_epoch_5c_cifar10_seed<seed>`

| What | Where |
|---|---|
| Main log (training and attack summary) | `<run>/MIA.log` |
| Log of one attack | `<run>/MIA_attack_1to0_<decoder>_seed<seed>/attack.log` |
| All scores | `saves/baseline/attack_results.csv` |
| Reconstructed images | `<run>/MIA_attack_1to0_<decoder>_seed<seed>/test/50/` |

`inp_*.jpg` is the original, `out_*.jpg` its reconstruction. File numbers go up in steps of 32: target image `i` (from 0) is number `32 * (i + 1)`.

Images, target sets, checkpoints and datasets are git-ignored and exist only locally.
