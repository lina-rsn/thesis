# RQ1a: restricted knowledge of the client model

## What is tested
How much attack success drops when the adversary knows less about the client model. 

| Knowledge | Attack (`--attack_scheme`) | What the adversary uses |
|---|---|---|
| White-box | `MIA` | client weights; decoders L0-L3 trained on the 10,000 CIFAR-10 test images |
| Grey-box | `unsplit` | client architecture only; alternately optimises the input and a randomly initialised client clone; no auxiliary data |
| Black-box | `fora` | neither weights nor architecture; trains a substitute client and a decoder on the first 5,000 CIFAR-10 test images |

UnSplit: Erdogan et al., 2022. FORA: Xu et al., CVPR 2024, [code](https://github.com/X1aoyangXu/FORA), adapted in `fora.py`.

## How to run
Run from this folder.

```bash
python main_MIA.py --random_seed 123                              # training, with FORA alongside
python main_test_MIA.py --random_seed 123 --attack_scheme fora
python main_test_MIA.py --random_seed 123 --attack_scheme unsplit
python main_test_MIA.py --random_seed 123 --attack_scheme MIA
```

`MIA` and `unsplit` only need a trained model. `fora` also needs `checkpoint_fora_200.tar`, which is written during training because FORA learns from the smashed data the server receives in each step.

## How it was run
- **Seeds:** 123-127. **Cut:** 2. **Target:** client 0.
- **Training:** same settings as the baseline, rerun with FORA attached. FORA does not influence the SFL training: for seeds 124-127 the epoch-200 weights are identical to the baseline. For seed 123 they differ (test accuracy 93.02 % vs. 93.27 %).
- **MIA:** as in the baseline (client 1 -> client 0, 50 epochs, Adam, lr 1e-3), on the smaller target set.
- **UnSplit:** 50 rounds of 100 input and 100 clone steps, lr 1e-3, TV weight 0.1, L2 weight 1.0, 128 images at a time.
- **FORA:** 15,800 attacker steps during training, then one decoding pass.

## Target images
`targets/train_cifar10_client0_n5000_*`: 5,000 CIFAR-10 training images, the first half of the baseline set. 

The number was halved because UnSplit and FORA were expected to take very long. Actual time per seed:

| Attack | Time |
|---|---|
| UnSplit | about 1 h 55 min (all 5 seeds: 9.6 h) |
| FORA | about 9 min for the attack, plus about 1.5 h of extra training time (4 h 40 min - 4 h 55 min instead of about 3 h 20 min) |
| MIA | about 55 min - 1 h per decoder, 3 h 45 min - 4 h for all four |

FID depends on the number of images. UnSplit and FORA should be compared with the MIA runs in this folder (5,000 images), not with the baseline FID (10,000 images).

## Logs and outputs
`<run>` = `saves/baseline/CifarResNet18_cut2_V1_epoch_5c_cifar10_seed<seed>`

| What | Where |
|---|---|
| Main log (training and attack summary) | `<run>/MIA.log` |
| Log of one attack | `<attack folder>/attack.log` |
| All scores | `saves/baseline/attack_results.csv` |
| Reconstructed images | `<attack folder>/test/50/` (FORA: `test/15800/`) |

Attack folders inside `<run>`:
- `MIA_attack_1to0_<decoder>_seed<seed>/`
- `unsplit_attack_-1to0_unsplit_seed<seed>/`
- `fora_attack_-1to0_fora_seed<seed>/`

`inp_*.jpg` is the original, `out_*.jpg` its reconstruction. For UnSplit, the file number is the target index (from 0). For MIA and FORA, target image `i` is number `32 * (i + 1)`.
