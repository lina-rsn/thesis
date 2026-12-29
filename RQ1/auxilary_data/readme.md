# RQ1b: restricted knowledge of the target data distribution

## What is tested
How much attack success drops when the adversary's auxiliary data does not come from the clients' distribution. The attack is the baseline decoder attack (L0-L3) with white-box access; only the data used to train the decoder changes. Everything else stays at the [baseline](../../baseline/readme.md).

| Auxiliary data (10,000 images each) | FID to client data |
|---|---|
| CIFAR-10 test (= baseline) | 5.23 |
| CINIC-10 test, ImageNet part only (no CIFAR-10 images) | 14.11 |
| STL-10 unlabeled, resized to 32x32 | 22.28 |
| CIFAR-100 test | 38.04 |

The FID values are in `aux_fid.csv`. Reference: two clients with the same distribution have an FID of 5.16.

## How to run
Run from this folder. **No training is needed**: the attack loads the epoch-200 weights from the baseline.

```bash
python measure_fid_target_aux.py      # FID table
for seed in 123 124 125 126 127; do python main_test_MIA.py --random_seed $seed --aux_dataset cifar100; done
```

`--aux_dataset`: `cifar10`, `cifar100`, `cinic10` or `stl10`. `run_rq1b.sh` holds the same loop for `cifar100`.

The baseline checkpoint folder (`baseline_dir`) and the target images are absolute paths to `~/Desktop/thesis/baseline` in `main_test_MIA.py`. (TODO: Adjust them if the project moves.)

## How it was run
- **Seeds:** 123-127. **Cut:** 2. **Auxiliary data:** `cifar100`, `cinic10`, `stl10`, each with L0-L3.
- **Attack:**  50 epochs, Adam, lr 1e-3, MSE loss.
- **Copied from the baseline, not rerun:** model weights, training logs, and the CIFAR-10 attack results (folders without `aux-` in the name).

> **Known issue:** `resnet_cifar.py` in this folder lacks the batch-norm fix that the baseline has. `get_smashed_data_size` runs random noise through the target client's model in training mode after the checkpoint is loaded, which shifts its batch-norm statistics. This lowers the scores of all three auxiliary sets compared with the baseline. A check with L0 on 500 images (seeds 124, 125, 127) gave a PSNR 0.6-1.5 dB lower than without the shift. The decoders are not affected, so only their evaluation has to be repeated.

## Target images
`train_cifar10_client0_n10000_*` from the baseline: 10,000 CIFAR-10 training images, the same for all seeds. 

## Logs and outputs
`<run>` = `saves/baseline/CifarResNet18_cut2_V1_epoch_5c_cifar10_seed<seed>`

| What | Where |
|---|---|
| Main log (copied training log and attack summary) | `<run>/MIA.log` |
| Log of one attack | `<run>/MIA_attack_1to0_<decoder>_aux-<dataset>_seed<seed>/attack.log` |
| All scores for the three auxiliary sets | `saves/baseline/attack_results.csv` |
| Reconstructed images | `<run>/MIA_attack_1to0_<decoder>_aux-<dataset>_seed<seed>/test/50/` |

`inp_<i>.jpg` is the original, `out_<i>.jpg` its reconstruction; `i` is the target index (from 0).