# SSCNN: strip-based streaming CNN training

Code and data for the paper

> Selvaganesh N, Shanthi D. **Memory-Efficient Convolutional Neural Network Training by Strip-Based Streaming with Application to Auditory Brainstem Response Classification.** *Traitement du Signal* (under revision, manuscript TS_47869).

Strip-based streaming runs the early layers of an unchanged CNN on full-width horizontal strips under gradient checkpointing. Each strip is extended by an analytic overlap, so the outputs and gradients are exactly those of conventional execution. Batch normalisation inside the streamed layers is frozen, so the method is meant for fine-tuning pretrained networks.

This repository contains the independent reimplementation used in Section 5.8 and in the revision experiments. It includes the strip scheduler, the equivalence tests, the benchmarks, the memory model and the ABR experiments.

## Requirements

- Google Colab (or any Linux machine) with an NVIDIA GPU; all results were produced on an NVIDIA Tesla T4 (16 GB).
- Python 3, PyTorch and torchvision with CUDA (see `requirements.txt`).
- Internet access for the PhysioNet download (Part 2) and the Kaggle dataset (Part 4).

## How to run (Google Colab)

1. Open a new Colab notebook and choose **Runtime → Change runtime type → T4 GPU**.
2. Paste each script from `code/` into its **own cell**, in the order below, in the **same session**.
3. Results are written to `MyDrive/sscnn_results` (or `/content/results` if Google Drive is not mounted).

| Script | What it does | Paper | Time on a T4 |
|---|---|---|---|
| `0_main_sscnn.py` | Strip/tile streaming, geometry (Eq. 1–3), FP64 exactness self-check, benchmarks, memory model. Switches `RUN_EXP1/2/4/6/8` run Experiments 1, 2, 4, 6, 8. Set all `RUN_*` to `False` to load the code only. | Sec. 5.8, Tables 6–7, S12–S16 | < 1 min (code only), ~2 h (all) |
| `1_part1_fp16_control.py` | FP16: strips vs conventional and cuDNN vs native in one session | Table S17 | ~10 min |
| `2_part2_sweep_images.py` | Downloads PhysioNet EARNDB/EARH, builds sweep-by-time ABR images | Sec. 5.8 | ~30 min |
| `3_part3_classification_and_curves.py` | Leave-one-pair-out classification of sweep images; training-curve comparison | Table 8, S18, Figure S1 | several hours (resumable) |
| `4_part4_kaggle_patient_splits.py` | Kaggle ABR images, patient-level splits, all models of Table 5 | Table 5, S5, S6b, S11 | ~15 min |
| `4b_part4b_seed_repeats.py` | SSCNN vs identical conventional network, 5 seeds × 5 splits (run after Part 4) | Table S21 | ~30 min |
| `5_part5_overlap_comparison.py` | Analytic overlap vs the probe of Pinckaers et al.; smallest exact overlap | Table S19 | ~5 min |
| `6_part6_offset_check.py` | Check of the constant memory-offset correction | Table S20 | ~15 min |

Parts 1–6 require the main cell to have been run first in the same session. Long parts save after every run and resume after a disconnect: run the main cell again, then the part.

## Data

- PhysioNet: Evoked Auditory Responses in Normals (EARNDB, https://doi.org/10.13026/C2NP4D) and in Hearing Impaired (EARH, https://doi.org/10.13026/C2Z664), Open Data Commons Attribution License v1.0.
- Kaggle ABR image dataset: https://www.kaggle.com/datasets/jafarsleman/auditory-brainstem-response-abr-dataset (only the 186 original images are used).

No data are redistributed here; the scripts download them.

## Results

`results/` holds the CSV files produced by the scripts and reported in the paper; see `results/README.md` for the mapping to tables.

## Citation

See `CITATION.cff`. Please cite the paper if you use this code.

## License

MIT License (see `LICENSE`).
