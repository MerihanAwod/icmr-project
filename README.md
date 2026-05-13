# I-CMR starter code

Starter implementation for the paper **"An Interpretable Cross-Modal Reasoning Framework for Explainable Crop Health Classification"**.

This scaffold gives you a working baseline in **PyTorch** with:

- image encoder for crop imagery
- text encoder for diagnostic prompts/questions
- cross-modal attention for lightweight reasoning
- multi-task heads for:
  - crop identity
  - health status
  - causal abnormality
- attention heatmap extraction for explainability
- template-based rationale generation as a practical starting point

## Project layout

- `src/icmr/data.py` — dataset, vocabulary, label encoding, transforms
- `src/icmr/model.py` — multimodal model and attention heatmap support
- `src/icmr/train.py` — training script
- `src/icmr/predict.py` — inference + heatmap export
- `src/icmr/demo_data.py` — synthetic demo dataset generator for quick smoke tests
- `data/sample_manifest.csv` — starter manifest template for your own dataset

## Expected dataset format

Prepare a CSV manifest with these columns:

- `image_path`
- `question`
- `crop_label`
- `status_label`
- `cause_label`
- `rationale` (optional for now)

Example rows:

| image_path | question | crop_label | status_label | cause_label |
|---|---|---|---|---|
| data/images/corn_001.jpg | What condition is visible on this crop? | corn | diseased | northern_leaf_blight |
| data/images/cotton_015.jpg | What explains the observed crop symptoms? | cotton | insect_damage | bollworm |
| data/images/rice_003.jpg | Is this crop healthy? | rice | healthy | none |

## Install

Create a virtual environment, then install the project in editable mode using `pyproject.toml`.

If you prefer, you can still install directly from `requirements.txt`.

## Quick demo

Before wiring the full crop dataset, you can generate a tiny synthetic dataset to test the whole pipeline.

Suggested flow:

1. generate demo data with `icmr.demo_data`
2. train using the generated `train.csv` and `val.csv`
3. run prediction on one of the generated images to confirm checkpoint loading and heatmap export

The demo images are intentionally simple and are only meant for plumbing checks, not real research evaluation.

## Train

Run the training entrypoint in `src/icmr/train.py` and pass your manifest path.

You can use `data/sample_manifest.csv` as a template for your own annotations.

For a first smoke test, the demo generator writes manifests to `data/demo/train.csv` and `data/demo/val.csv`.

Key arguments:

- `--train-csv`
- `--val-csv`
- `--epochs`
- `--batch-size`
- `--lr`
- `--checkpoint`

## Predict

Use `src/icmr/predict.py` with:

- `--checkpoint`
- `--image`
- `--question`
- `--output-dir`

Prediction automatically reuses the saved image size and question length from the checkpoint unless you override them.

It will output:

- predicted crop label
- predicted status label
- predicted cause label
- a short rationale
- an attention heatmap image

## Notes

This is a **starter** rather than the paper's final full system. A few paper-aligned upgrades you can add next:

1. replace the ResNet backbone with a detector/ROI model such as Faster R-CNN
2. replace template rationales with a trainable decoder or instruction-tuned language head
3. add explicit alignment losses between attention regions and rationale keywords
4. include Grad-CAM++ or Layer-CAM for stronger visual explanations
5. integrate real agricultural datasets and balanced splits

In short: enough to get experiments moving, without making your GPU cry on day one.
