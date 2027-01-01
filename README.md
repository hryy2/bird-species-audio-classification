# Bird Species Audio Classification

This project identifies bird species from short audio recordings. It uses audio features and traditional machine learning models rather than deep learning.

## Data

The project uses [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026), a Kaggle competition dataset with 35,549 training recordings covering 206 species. Most recordings are of birds, but the dataset also includes some other animals, such as insects.

The recordings were contributed by users of [xeno-canto](https://xeno-canto.org/) and [iNaturalist](https://www.inaturalist.org/).

**The audio files are not included in this repository.** To run the project, download them yourself from [Kaggle](https://www.kaggle.com/competitions/birdclef-2026/data) after accepting the [competition rules](https://www.kaggle.com/competitions/birdclef-2026/rules), which do not allow the data to be redistributed. For the same reason, notebook outputs that printed parts of the dataset have been cleared.

The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), so it requires credit and cannot be used commercially. Each recording also has its own licence, listed in `train.csv`.

Citation:

> Stefan Kahl, Tom Denton, Larissa Sugai, Liliana Piatti, Ryan Holbrook, Holger Klinck, and Ashley Oldacre. BirdCLEF+ 2026. https://www.kaggle.com/competitions/birdclef-2026, 2026. Kaggle.

## Method

- **Feature extraction:** The first 3 seconds of each recording are converted into 71 features using librosa. These include loudness, zero-crossing rate, spectral shape, silence ratio, and the mean and spread of 30 MFCCs. MFCCs describe the overall characteristics of a sound.
- **Models:** kNN, decision tree, Random Forest, logistic regression, and linear SVM are tested. Their results are compared with a baseline that always predicts the most common species.
- **Evaluation metric:** Macro F1 is used because it gives each species equal weight. The number of recordings per species ranges from 1 to 499, so accuracy alone could favour species with more recordings.

## Results

The following results are from a held-out test set containing 20% of the data.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic regression | **0.241** | **0.194** |
| Linear SVM | 0.223 | 0.193 |
| Random Forest | 0.178 | 0.147 |
| kNN (k=31) | 0.170 | 0.146 |
| Decision tree | 0.068 | 0.036 |
| Most common species | 0.014 | 0.000 |

![Macro F1 by model](docs/macro-f1.png)

A few findings from the experiments:

- The best Kaggle score was 0.528.
- Logistic regression and linear SVM performed better than kNN and the tree-based models.
- Selecting 27 of the 68 features with a Random Forest slightly improved the cross-validated accuracy of kNN, from 0.162 to 0.171.

## Limitations

- The results are clearly better than the baseline, but the scores are still low. One limitation is that each recording is represented by a single row of averaged features, so changes in a bird call over time are not captured.
- Only the first 3 seconds of each recording are used. Calls that happen later in a recording may therefore be missed.
- During kNN tuning, recordings were sampled with replacement. This meant that copies of the same recording could appear in both the training and validation folds, making the cross-validation score of 0.281 too optimistic. The held-out test score of 0.170 is a more reliable measure of performance.

## Run it

`bird-audio-classification.ipynb` was written to run in a Kaggle notebook with the competition dataset attached. Feature extraction took about 20 minutes. To run the notebook in another environment, update `BASE_DIR` near the top of the notebook to point to the data directory.

## Background

This project started as university coursework completed by a team of two. It has since been tidied up and organised as a standalone project.

I worked on the model experiments, comparing the results, and parts of the kNN and feature-selection work. My teammate led the feature engineering and clustering work.
