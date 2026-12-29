# RQ2: cut layer depth

## What is tested
How attack success changes when more layers stay on the client. The attack is the baseline decoder attack (L0-L3, white-box, CIFAR-10 test images as auxiliary data). Everything else stays at the [baseline](../../baseline/readme.md).

| `--cutlayer` | Client part of ResNet-18 | Smashed data |
|---|---|---|
| 2 (baseline) | stem + first block of stage 1 | 64x32x32 |
| 3 | stem + stage 1 | 64x32x32 |
| 5 | stem + stages 1-2 | 128x16x16 |
| 7 | stem + stages 1-3 | 256x8x8 |

## How to run
Run from this folder. The model has to be **retrained** for every cut, because the cut changes which layers are averaged across clients.

```bash
python main_MIA.py --cutlayer 5 --random_seed 123        # training
python main_test_MIA.py --cutlayer 5 --random_seed 123   # attack with L0-L3
```

The default target image path in `main_test_MIA.py` is absolute (`~/Desktop/thesis/baseline/targets/`). TODO: Adjust 

## How it was run
- **Training:** cuts 3, 5 and 7, seeds 123-127, 200 epochs, batch size 128, lr 0.05; about 3 h 10 min - 3 h 25 min per run. Cut 2 is taken from the baseline.
- **Attack:** client 1 -> client 0, 50 epochs, Adam, lr 1e-3, MSE loss.

Status on 2026-12-29:

| Cut | Training | Attack |
|---|---|---|
| 3 | done, 5 seeds | done, 5 seeds |
| 5 | done, 5 seeds | seed 123 done, seed 124 running, 125-127 open |
| 7 | done, 5 seeds | open |

## Target images
`baseline/targets/train_cifar10_client0_n10000_*`: 10,000 CIFAR-10 training images, the same for all seeds and cuts. 

## Logs and outputs
`<run>` = `saves/baseline/CifarResNet18_cut<cut>_V1_epoch_5c_cifar10_seed<seed>`

| What | Where |
|---|---|
| Main log (training and attack summary) | `<run>/MIA.log` |
| Log of one attack | `<run>/MIA_attack_1to0_<decoder>_seed<seed>/attack.log` (while running: `<run>/MIA_attack_1_0.log`) |
| All scores | `saves/baseline/attack_results.csv` |
| Reconstructed images | `<run>/MIA_attack_1to0_<decoder>_seed<seed>/test/50/` |

`inp_*.jpg` is the original, `out_*.jpg` its reconstruction; target image `i` (from 0) is number `32 * (i + 1)`.

**Cut 3:** only `MIA.log` was copied back from the other machine. The scores are at the end of each `MIA.log`; the attack logs, images and CSV rows are not in this folder.
