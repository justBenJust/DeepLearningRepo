# Snap or Retake: Document Photo Usability

The selected submission is `submissions/ensemble_convnext.csv`: 75%
ConvNeXt-tiny at 768 px (seed 14) and 25% ConvNeXt-tiny at 512 px (seed 42).
Both use ImageNet-pretrained backbones, fine-tuned on the training data.
Each component averages four `group_strict` fold models.
Configurations and experiment results are in [EXPERIMENTS.md](EXPERIMENTS.md).

## Environment and data

Run commands from this directory. Docker and Docker Compose are required.
The Dockerfile provides PyTorch 2.4.1 with CUDA 12.4; Python dependencies are
specified in `requirements.txt`.

```bash
docker compose build
```

Place the released training and competition data here:

```text
data/raw/train.csv
data/raw/train/                  1841 training images
data/raw/test/                   1628 test images
data/raw/sample_submission.csv
```

## Trained checkpoints

[Download the checkpoint folders — BME OneDrive](https://bmeedu-my.sharepoint.com/:f:/r/personal/benjaminszucs214_edu_bme_hu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fbenjaminszucs214%5Fedu%5Fbme%5Fhu%2FDocuments%2FDeeplearning%5Fcheckpoint&share=cgrVA2M%5FfvlqTYZ8mMsVS3%2DIEgUDplVd%5Fhs3mFKIqw8WRdkaNw).

[Download the checkpoint folders — alternative OneDrive link](https://panorinformatika-my.sharepoint.com/:f:/g/personal/szucs_benjamin_panorinformatika_hu/IgBDhHaPUPlBRZtJjgIWd0NaAa--MWYVhkM-l4irEs-WkEQ?e=hrySUe).

Copy `convnext_tiny_768/` and `convnext_tiny_512/` into `models/`.
All eight `.pt` files are required. Also copy the four `*_val.csv` files
from each folder: the ensemble script uses them to evaluate OOF predictions.
The download must remain accessible until the end of the exam period.

| File inside `models/` | Size (bytes) | SHA-256 |
|---|---:|---|
| `convnext_tiny_512/convnext_tiny_512_fold0_seed42.pt` | 111351095 | `769eecb0b58557897d13351f14288bcc9b8ad9234e126496ff304cb9be84ccd7` |
| `convnext_tiny_512/convnext_tiny_512_fold1_seed42.pt` | 111351095 | `a794835a0ccb80592f5fee3e693ccbf8c19e7ab4f2c202c53ea6958faee83aaa` |
| `convnext_tiny_512/convnext_tiny_512_fold2_seed42.pt` | 111351095 | `2210b039d03da15ee7a21555adfc461662fbba1f108849aac37559250feef2fb` |
| `convnext_tiny_512/convnext_tiny_512_fold3_seed42.pt` | 111351095 | `124d5663f1bf5b95fcfaaacaa6f547f53c8f41aef996c7ccda8f570811295f5c` |
| `convnext_tiny_768/convnext_tiny_768_fold0_seed14.pt` | 111351095 | `866a9188c37b7b02982fd78286d70024cb329d7183dbb40c66c4a08b13e7295a` |
| `convnext_tiny_768/convnext_tiny_768_fold1_seed14.pt` | 111351095 | `158841f1394196bdc255c9e8299283bc9fb190e9816e82e6c8f4a31e7cc5edbc` |
| `convnext_tiny_768/convnext_tiny_768_fold2_seed14.pt` | 111351095 | `800f0b154cfa505b9a15adc624a0d643c5da01da2b193071c863378c3d105eb5` |
| `convnext_tiny_768/convnext_tiny_768_fold3_seed14.pt` | 111351095 | `ba2331fd4a149a93e536b1af2c6b0c5c40c11e2270d9d0e9709f09231d8ce531` |
Verify the downloaded weights from the project directory:

```bash
docker compose run --rm -T dev sha256sum -c checkpoints.sha256
```

## Reproduce the selected submission

```bash
docker compose run --rm -T dev python -m src.prepare
docker compose run --rm -T dev bash -c 'python -m src.predict models/convnext_tiny_768/*_fold?_seed14.pt --batch-size 8 --workers 2 --out submissions/convnext_tiny_768.csv'
docker compose run --rm -T dev bash -c 'python -m src.predict models/convnext_tiny_512/*_fold?_seed42.pt --batch-size 8 --workers 2 --out submissions/convnext_tiny_512.csv'
docker compose run --rm -T dev python scripts/ensemble.py --runs models/convnext_tiny_768 models/convnext_tiny_512 --subs submissions/convnext_tiny_768.csv submissions/convnext_tiny_512.csv --weights 0.75 0.25 --out submissions/ensemble_convnext.csv
docker compose run --rm -T dev python scripts/check_submission.py submissions/ensemble_convnext.csv
```

Inference uses the saved checkpoint configurations and does not download
pretrained weights or require W&B credentials. The output contains
`image_id,usability` for all 1628 test images.

## Local notebook (optional, reproducability can be done with only commands)

After building the Docker image and placing the data and checkpoints as above,
start Jupyter from this directory:

```bash
docker compose run --rm -p 127.0.0.1:8889:8888 lab
```

Open `http://localhost:8889/lab/tree/reproduce_local.ipynb` and run the cells
in order. The notebook verifies the checkpoint checksums, prepares the images,
generates both component predictions, combines them with weights 0.75/0.25,
and compares the ensemble with [the original submission](ensemble_convnext_original.csv).
This reference CSV is included alongside the notebook and is not overwritten.

New predictions and `comparison.json` are written to `models/local_reproduction/`.
No API keys, Kaggle account or GitHub token are required. CPU inference can
take several hours; do not run the notebook alongside another inference run.
The notebook can be opened in an existing local Jupyter session using the
dependencies in this project's Docker environment.

## Training configurations

`configs/convnext_tiny_768.yaml` and `configs/convnext_tiny_512.yaml` contain
the configurations saved in the selected checkpoints, including seed, AMP
and data-loading workers. The 768 px model used seed 14, float32 and two
workers; the 512 px model used seed 42, AMP (float16 on T4) and two workers.
To retrain the four folds on a GPU, run:

```bash
docker compose run --rm -T dev bash -c 'for k in 0 1 2 3; do python -m src.train --config configs/convnext_tiny_768.yaml --fold "$k" --out models/retrain_convnext_tiny_768 || exit; done'
docker compose run --rm -T dev bash -c 'for k in 0 1 2 3; do python -m src.train --config configs/convnext_tiny_512.yaml --fold "$k" --out models/retrain_convnext_tiny_512 || exit; done'
```

Training starts from ImageNet weights and can require an initial download.
These commands preserve the selected checkpoints in their original folders.
The reproduction check below concerns inference from the selected weights;
it does not assert identical results from retraining on a different system.

## Reproduction check

All eight checkpoints were used to regenerate the selected ensemble on a
Kaggle Tesla T4 GPU with batch size 8 and two data-loading workers. The output
passed the submission check and was compared with the original ensemble CSV
by `image_id` across all 1628 images.

The [comparison result](comparison.json) records a maximum absolute difference
of 0.000025, a mean absolute difference of 0.0000028424 and an RMSE between
predictions of 0.0000050690. The predictions are numerically close, but not
exactly identical. These differences measure agreement with the original CSV,
not accuracy against test labels.
