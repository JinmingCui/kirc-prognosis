# Does AQP1 Predict Survival in Kidney Cancer? A Validation in TCGA-KIRC

**Online calculator:** https://jinmingcui.shinyapps.io/aqp1-survival-calculator/ (for research and learning only, not for clinical use)

## Background

AQP1 (aquaporin-1) is a channel protein that transports water. It is highly expressed in the normal kidney.

In our previous study ([Liu et al., 2025](https://doi.org/10.1186/s40246-025-00726-9)), we measured AQP1 protein in tumors from 370 patients at Xinhua Hospital in Shanghai. We found two things. First, tumors had less AQP1 than normal kidney tissue. Second, patients with high AQP1 lived longer, and this was still true after we considered other factors such as stage.

This leads to the question of this project: does the same result appear in a different group of patients? To answer it, I used TCGA-KIRC, a public dataset of patients with clear cell renal cell carcinoma (ccRCC), which is the most common type of kidney cancer. There is also an important difference in the method. The previous study measured protein, whereas this project uses RNA sequencing data. In other words, this project tests the same idea in different patients and with a different measurement. If the result still holds, it is more convincing.

The project has two parts:

1. **Survival analysis** (`R/01_aqp1_survival.R`). Do patients with high AQP1 live longer, even after considering age, stage, and sex?
2. **Prediction model** (`R/02_nomogram.R` and `app/`). Can AQP1, age, and stage be combined to estimate a patient's chance of survival at 1, 3, and 5 years?

## Data

All data were downloaded from the [UCSC Xena](https://xenabrowser.net/) GDC TCGA-KIRC hub in October 2026.

| File | Content |
|---|---|
| `data/raw/TCGA-KIRC.star_tpm.tsv.gz` | Gene expression (RNA-seq), log2(TPM+1) |
| `data/raw/TCGA-KIRC.survival.tsv.gz` | Overall survival time and status |
| `data/raw/TCGA-KIRC.clinical.tsv.gz` | Clinical information (age, pathologic stage, sex) |

The data files are not in this repository because they are too large. See [How to reproduce](#how-to-reproduce) for where to put them.

### Which patients were included

Not every sample could be used. The table shows how the number changed at each step.

| Step | Samples / patients |
|---|---|
| All samples with expression data | 610 |
| Primary tumor samples only (barcode type `01`) | 537 |
| With survival data | 533 |
| One sample per patient | **529 patients** (173 deaths) |
| With age and stage available | 526 patients (172 deaths) |

Normal tissue samples were removed because the question is about AQP1 in the tumor. Four patients had two tumor samples (`01A` and `01B`), so only the `01A` sample was kept. Otherwise, the same person would be counted twice. The median follow-up time was 3.3 years.

## Methods

### Part 1: Survival analysis

1. **Grouping.** Patients were divided into a high group and a low group at the median AQP1 expression (9.04). The median was chosen before looking at the results. Some studies choose the "best" cut-off instead, but that can make the effect look stronger than it really is.
2. **Kaplan-Meier curve.** The survival of the two groups was compared with a Kaplan-Meier curve and the log-rank test.
3. **Univariate Cox regression.** This gives the hazard ratio (HR), which shows how much lower or higher the risk of death is in the high group.
4. **Multivariable Cox regression.** AQP1, age, and stage were put into the same model. The reason is simple: patients with low AQP1 may also be older or at a later stage, and those patients would die earlier anyway. Therefore, we need to check whether AQP1 still matters when age and stage are the same. Sex was added in a further check.
5. **AQP1 by stage.** AQP1 expression was compared across the four stages with the Kruskal-Wallis test.

### Part 2: Prediction model

6. **Nomogram.** A Cox model with AQP1, age, and stage was turned into a nomogram, which is a chart for estimating survival at 1, 3, and 5 years. Sex was left out because it was not related to survival in this data.
7. **Discrimination.** The C-index shows how well the model can tell which of two patients will die first. A value of 0.5 means guessing, and 1.0 means perfect.
8. **Calibration.** Patients were divided into five groups of about 105. In each group, the predicted 5-year survival was compared with what really happened. Bootstrap resampling (200 times) was used to make the check more honest.
9. **Does AQP1 help?** The model was compared with a model that only has age and stage.
10. **Online calculator.** The model was made into a Shiny web application.

All analyses were done in R 4.6.1 with the `tidyverse`, `survival`, `survminer`, `rms`, and `shiny` packages.

## Results

### 1. Patients with high AQP1 lived longer

![Kaplan-Meier curve](figures/aqp1_km.png)

The orange line (high AQP1) stays above the blue line (low AQP1) the whole time. At 5 years, about 78% of the high group were still alive, compared with about 50% of the low group. This difference is very unlikely to be due to chance (log-rank p < 0.0001). According to the univariate Cox model, the high group had a 64% lower risk of death (HR = 0.36, 95% CI 0.26–0.50).

### 2. AQP1 still matters when age and stage are the same

![Forest plot](figures/forest_plot.png)

To better understand this result, we need to consider age and stage. After adjusting for both, high AQP1 was still related to a lower risk of death (HR = 0.55, 95% CI 0.39–0.77, p < 0.001). In other words, between two patients of the same age and the same stage, the one with high AQP1 had about 45% lower risk. As most people would expect, older patients and patients at a later stage had a higher risk (Stage III: HR = 2.33; Stage IV: HR = 5.69).

Adding sex did not change the result (HR = 0.51, 95% CI 0.36–0.72). Sex itself was not related to survival (HR = 0.77, 95% CI 0.55–1.07).

### 3. AQP1 is lower in later stages

![AQP1 by stage](figures/aqp1_by_stage.png)

The median AQP1 went down step by step, from 9.49 in Stage I to 8.33 in Stage IV (Kruskal-Wallis p = 2.3 × 10⁻¹⁰). This explains why the HR changed from 0.36 to 0.55 after stage was added. Patients with low AQP1 were more often at a later stage, so part of the first result was actually caused by stage.

However, the groups overlap a lot. Some Stage I patients had very low AQP1, and some Stage IV patients had high AQP1. Therefore, AQP1 is not just another way of measuring stage, and it still gives extra information. The same pattern was seen in our previous study, where the high AQP1 group had more early-stage patients.

### 4. A nomogram for estimating survival

![Nomogram](figures/nomogram.png)

To use the nomogram, find the points for AQP1, age, and stage on the top scale, add them up, and then read the survival below the total. For example, a 60-year-old patient at Stage III with low AQP1 has a predicted survival of 87% at 1 year, 68% at 3 years, and 52% at 5 years.

The C-index of this model was 0.77.

### 5. The predictions were close to what really happened

![Calibration curve](figures/calibration_5year.png)

If the model is accurate, the points should be on the dashed line. In all five groups, the difference between the predicted and the real 5-year survival was about 3 percentage points or less.

### 6. AQP1 helps, but only a little

| Model | C-index |
|---|---|
| Age + stage | 0.761 |
| Age + stage + AQP1 | 0.770 |

Adding AQP1 made the model fit the data better, and this was not due to chance (likelihood ratio test p = 0.0004). However, the C-index only increased by 0.008. It can be inferred that most of the prediction comes from stage and age, and AQP1 adds a small amount on top of them.

### 7. Online calculator

The model can be used here: https://jinmingcui.shinyapps.io/aqp1-survival-calculator/

The user chooses the AQP1 group, age, and stage, and the calculator shows the predicted survival at 1, 3, and 5 years.

## Conclusion

In 529 patients with ccRCC from TCGA, patients with high AQP1 lived longer. This was still true after considering age, stage, and sex. Therefore, the finding of our previous study was confirmed in different patients and with a different measurement. A nomogram with AQP1, age, and stage gave predictions that were close to the real outcomes, although AQP1 itself only improved the prediction slightly.

## Limitations

This project has several limitations, and it is important to be clear about them.

- **It is a validation, not a new discovery.** The link between AQP1 and survival in ccRCC has been reported before. Similar nomograms have also been published, for example in [Liu et al., 2025](https://doi.org/10.1186/s40246-025-00726-9) and in a [2026 study](https://www.mdpi.com/1422-0067/27/12/5215) that reported a similar HR of 0.51. The prediction model here was mainly built for learning.
- **The model was only tested on the same patients it was built from.** Bootstrap makes this check more honest, but it is not the same as testing on new patients.
- **The calculator cannot be used in a hospital.** It needs the AQP1 RNA level of the tumor, which is not measured in routine care.
- **Tumor grade is missing.** Grade is an important factor in ccRCC, but in the clinical file every sample was marked "Not Reported".
- **The RNA comes from the whole piece of tissue.** AQP1 is also high in blood vessels and in normal kidney tubules. Therefore, high AQP1 in a sample may partly mean more blood vessels or more normal tissue, and not only the cancer cells.
- **Only overall survival was studied.** Death from other causes is also counted.
- **The assumption of the Cox model was not tested.**
- **Dividing AQP1 into two groups loses information.**
- **This is correlation, not causation.** The data cannot show that AQP1 itself makes patients live longer.
- **The patients are not recent.** Most of them were diagnosed between 2000 and the early 2010s, before modern immunotherapy.

## How to reproduce

1. Download the three files listed in [Data](#data) from the UCSC Xena GDC TCGA-KIRC hub.
2. Put them in `data/raw/`. This directory is reserved for local source data, which are not committed to Git.
3. Open `kirc-prognosis.Rproj` in RStudio. Keep the project root as the working directory when running the scripts.
4. Install the packages (only once):
   ```r
   install.packages(c("tidyverse", "survival", "survminer", "rms", "shiny"))
   ```
5. Open `R/01_aqp1_survival.R` and click **Source**.
6. Open `R/02_nomogram.R` and click **Source**. It uses the results of the first script, so the order matters. The figures are saved in the `figures/` folder.
7. To open the calculator on your own computer:
   ```r
   shiny::runApp("app")
   ```

## Repository structure

```
kirc-prognosis/
├── R/
│   ├── 01_aqp1_survival.R  # Part 1: survival analysis
│   └── 02_nomogram.R       # Part 2: nomogram, calibration, model comparison
├── app/
│   ├── app.R               # Shiny calculator
│   └── model.rds           # The fitted model used by the calculator
├── data/
│   └── raw/                # Local source data; excluded from Git
├── figures/                # Output figures
├── nfl-wr-success/         # Separate NFL wide receiver prediction project
├── kirc-prognosis.Rproj    # RStudio project file
├── LICENSE
└── README.md
```

## Acknowledgments

- Data: The Cancer Genome Atlas (TCGA) Research Network, accessed via UCSC Xena.

## Reference

Liu Y, Lyu D, Yao Y, Cui J, et al. The comprehensive potential of AQP1 as a tumor biomarker: evidence from kidney neoplasm cohorts, cell experiments and pan-cancer analysis. *Human Genomics*. 2025;19:15. [doi:10.1186/s40246-025-00726-9](https://doi.org/10.1186/s40246-025-00726-9)
