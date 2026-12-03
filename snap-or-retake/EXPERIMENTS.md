# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, your own run (about 0.194) | | `configs/reference.yaml` | | | | | | yes |
| 0b | image_size 512 (CPU), lab 5 numbers | four folds fit on a CPU | `configs/reference.yaml` + `image_size: 512` | 0.190 | 0.199 | 0.238 | 0.190 | 0.207 | yes |
| 1 | lr 1e-3 (on top of 0b) | smaller steps, the training curves were noisy | `configs/lr1e-3.yaml` | 0.1921 | 0.2070 | 0.2335 | 0.1976 | 0.2093 | no |
| 2 | pretrained ResNet-18 (ImageNet), 512 px, fine-tune all (on top of 0b) | ImageNet features instead of learning from 1841 photos; lower lr so the pretrained weights survive | `configs/resnet18.yaml` (Kaggle T4, amp off) | 0.1384 | 0.1277 | 0.1651 | 0.1444 | 0.1468 | yes |
| 3 | | | | | | | | | |
| 4 | | | | | | | | | |

**Selected submission:** step 2, `submissions/resnet18.csv`, public RMSE 0.16939,
checkpoint `models/resnet18/resnet18_512_fold?_seed42.pt` (Kaggle notebook output).
