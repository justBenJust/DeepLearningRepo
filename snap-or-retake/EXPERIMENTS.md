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
| 0 | the reference, own run (CPU, seed 42, 768 px) | original reference measured on the same four group_strict folds | `configs/reference.yaml` | 0.1796 | 0.1830 | 0.2305 | 0.1749 | 0.1951 | yes |
| 0b | image_size 512 (CPU), lab 5 numbers | four folds fit on a CPU | `configs/reference_512_cpu.yaml` (reconstructed from the recorded override) | 0.190 | 0.199 | 0.238 | 0.190 | 0.207 | yes |
| 1 | lr 1e-3 (on top of 0b) | smaller steps, the training curves were noisy | `configs/lr1e-3.yaml` | 0.1921 | 0.2070 | 0.2335 | 0.1976 | 0.2093 | no |
| 2 | pretrained ResNet-18 (ImageNet), 512 px, fine-tune all (on top of 0b) | ImageNet features instead of learning from 1841 photos; lower lr so the pretrained weights survive | `configs/resnet18.yaml` (Kaggle T4, amp off) | 0.1384 | 0.1277 | 0.1651 | 0.1444 | 0.1468 | yes |
| 3 | image_size 768 (on top of 2) | usability depends on fine detail (blur, legibility) that 512 px loses | `configs/resnet18_768.yaml` + `--seed 14` (Kaggle T4, amp off) | 0.1374 | 0.1292 | 0.1575 | 0.1279 | 0.1394 | yes |
| 4 | image_size 1024 (on top of 3) | 768 px helped; the cache is 1024 px, so the full resolution is the next step | `configs/resnet18_1024.yaml` + `--seed 14` (Kaggle T4, amp off) | 0.1242 | 0.1344 | 0.1562 | 0.1290 | 0.1375 | yes |
| 5 | ensemble: mean of steps 2, 3 and 4 (on top of 4) | the three image sizes see different detail, averaging cancels part of their errors | `python scripts/ensemble.py --runs models/resnet18 models/resnet18_768 models/resnet18_1024 --subs submissions/resnet18.csv submissions/resnet18_768.csv submissions/resnet18_1024.csv --weights 1 1 1 --out submissions/ensemble_resnet18.csv` | 0.1230 | 0.1228 | 0.1519 | 0.1258 | 0.1329 | yes |
| 6 | ConvNeXt-tiny (ImageNet) instead of the ResNet-18 ensemble, 768 px, batch 8 (on top of 3) | a stronger, more modern backbone (ImageNet top-1 82.5 % vs 69.8 %); batch halved to fit the T4 in float32 | `configs/convnext_tiny_768.yaml` + `--seed 14` (Kaggle T4, amp off) | 0.1153 | 0.1170 | 0.1296 | 0.1127 | 0.1192 | yes |
| 7 | ConvNeXt-tiny, 512 px (lecture 6) (on top of 2) | the best ImageNet model (82.5 % top-1) that fits the T4 in 16 bits; price on the T4: 0.343 s per step, 5.7 GB peak, 23.6 GPU minutes for four folds (ResNet-18: 0.108 s, 1.3 GB, 7.5 min) | `configs/convnext_tiny_512.yaml` (Kaggle T4, float16) | 0.1331 | 0.1327 | 0.1347 | 0.1280 | 0.1319 | yes |
| 8 | ensemble: 0.75 x step 6 + 0.25 x step 7 (on top of 6 and 7) | the 512 px model sees the page at another scale and fails on other photographs; the stronger 768 px model gets the larger weight | `python scripts/ensemble.py --runs models/convnext_tiny_768 models/convnext_tiny_512 --subs submissions/convnext_tiny_768.csv submissions/convnext_tiny_512.csv --weights 0.75 0.25 --out submissions/ensemble_convnext.csv` | 0.1148 | 0.1167 | 0.1259 | 0.1129 | 0.1179 | yes |

**Selected submission:** step 8, `submissions/ensemble_convnext.csv`, out-of-fold RMSE 0.1179.
Weighted ensemble: 0.75 x step 6 (ConvNeXt-tiny, 768 px) + 0.25 x step 7
(ConvNeXt-tiny, 512 px), each using the mean prediction of its four fold models.
Public RMSE: 0.13987 (Kaggle submission screenshot); private RMSE is not yet known.
The uploaded ensemble uses weights 0.75/0.25
The Kaggle description's 0.72/0.25 is a typo


**Lab 7, Task 3 — error analysis:** The ResNet-18 baseline's worst document
family is `sparse` (RMSE 0.1930, bias +0.0611), so it underestimates usability
on average. 
A possible explanation is that large blank areas are more relevant in the models features, and the model becomes less accurate on the text regions