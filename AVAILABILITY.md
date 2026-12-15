# Availability statement drafts

## Code availability

The source code, environment specification, model configuration, data-preparation utilities, and training and evaluation scripts for this study are available at <https://github.com/GuanglinZhang/StageSelective-Mamba>. The repository includes the final `UltraLightDynamicStemAll6SMBStageScaleFinal` implementation and commands for ISIC2017, ISIC2018, and frozen-checkpoint PH2 evaluation. No test-set-based checkpoint or threshold selection is performed.

Use this wording only after the repository is public, the tagged release matches the submitted code, and the third-party licensing issue documented in `CHECK_REPORT.md` has been resolved.

## Data availability

ISIC2017 and ISIC2018 are available from the official ISIC Challenge data portal at <https://challenge.isic-archive.com/data/>. PH2 is available from the official Universidade do Porto PH2 page at <https://www.fc.up.pt/addi/ph2%20database.html> under its provider's terms. Raw dataset files are not redistributed in the repository. Data-preparation code and the required directory structure are provided. The PH2 provider prohibits redistribution and commercial use.

The ordered image-ID split manifests used in the reported experiments are archived in `splits/` in the repository, and `prepare_isic.py --split-manifest` reconstructs the data arrays from them. Raw dataset files are not redistributed.
