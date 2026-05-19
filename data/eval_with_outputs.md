# Evaluation Set with System Outputs

Source eval run: `budget-5_1778109346.json` (budget tier $5).
Each question has the gold answer (with notes on how it was derived), the system's actual output, and the automated judge's score and reasoning.

## T1 (5 questions)

### Q01: What accuracy does the AffectNet paper report on its own benchmark?

**Gold answer.** ~0.72 (categorical, valence-arousal model)

_Notes on how the gold was derived._ from metrics table for AffectNet paper

**System answer.**

```
The available data does not contain the accuracy figure self-reported by the original AffectNet paper on its own benchmark. The backend sources reference AffectNet only as a dataset used by other methods, rather than citing the original paper's own performance results. To find this figure, you would need to consult the original AffectNet publication directly (Mollahosseini et al., 2017/2019).

---
_Underlying data:_
The provided sections do not contain information about the accuracy reported by the AffectNet paper on its own benchmark. The sections reference AffectNet as a dataset used by other methods, but do not cite the original AffectNet paper's self-reported accuracy.

**Citations:**
  - P3a1d483919: Learning Deep Global Multi-Scale and Local Attention Features for Faci (2021, 337 cites)
  - P321328fb88: Facial emotion recognition using deep learning: review and insights (2020, 324 cites)
  - P8a38375a82: Distract Your Attention: Multi-Head Cross Attention Network for Facial (2023, 245 cites)

_Confidence: medium (0.60); tier T1_
```

_Judge score: 0.00. The system answer explicitly states it cannot find the accuracy figure and provides no numerical answer, while the gold answer specifies ~0.72 for the categorical valence-arousal model reported by the_

### Q02: What architecture does 'Going Deeper in Facial Expression Recognition' propose?

**Gold answer.** CNN-based (backbone: Inception)

_Notes on how the gold was derived._ from architectures table

**System answer.**

```
**"Going Deeper in Facial Expression Recognition"** proposes a CNN architecture combining **two convolutional layers** (each followed by max pooling) **with four Inception layers**. This Inception-based network contains 25.0 million parameters, takes registered facial images as input, and classifies them into six basic expressions plus neutral. The architecture outperforms traditional CNNs such as AlexNet in both accuracy and training efficiency across multiple facial expression datasets.

---
_Underlying data:_
The paper proposes a **CNN architecture with two convolutional layers (each followed by max pooling) and four Inception layers**. This Inception-based network contains 25.0M parameters, takes registered facial images as input, and classifies them into six basic expressions plus neutral. The architecture outperforms traditional CNNs like AlexNet in both accuracy and training time across multiple facial expression datasets.

**Citations:**
  - P2bbf566293: Going deeper in facial expression recognition using deep neural networ (2016, 1061 cites)

_Confidence: high (0.95); tier T1_
```

_Judge score: 1.00. The system answer correctly identifies the CNN-based architecture with Inception layers (backbone: Inception), which matches the gold answer. The additional details about two convolutional layers, fou_

### Q03: What dataset does the Deep FER Survey by Li & Deng review?

**Gold answer.** Multiple FER benchmarks including FER2013, AffectNet, RAF-DB, CK+, MMI, JAFFE, SFEW, BU-3DFE, BP4D

_Notes on how the gold was derived._ standard datasets covered by major FER surveys

**System answer.**

```
Based on the available data, the Deep FER Survey by Li & Deng specifically mentions **FER2013** as one of the facial expression recognition datasets reviewed, noting it in the context of small dataset sizes. However, the available sections do not provide a comprehensive list of all datasets covered in that survey.

---
_Underlying data:_
Based on the sections provided, the Deep FER Survey by Li & Deng mentions **FER2013** as one of the available FER datasets, referenced in the context of small dataset sizes. However, the sections provided do not give a comprehensive list of all datasets reviewed in that survey.

**Citations:**
  - P96b0f6a53d: Deep Facial Expression Recognition: A Survey (2020, 1591 cites)
  - P160fbc857d: Facial Expression Recognition using Convolutional Neural Networks: Sta (2016, 213 cites)

_Confidence: medium (0.60); tier T1_
```

_Judge score: 0.30. The system answer correctly identifies FER2013 as one dataset reviewed, but fails to mention the other 8 datasets in the gold answer (AffectNet, RAF-DB, CK+, MMI, JAFFE, SFEW, BU-3DFE, BP4D). The syst_

### Q04: What is the primary contribution of the FACES database paper?

**Gold answer.** A facial expression database featuring young, middle-aged, and older adults with multiple basic emotions

_Notes on how the gold was derived._ from FACES (Ebner et al. 2010) abstract

**System answer.**

```
The backend data is insufficient to definitively identify "the FACES database paper" from the available context, as multiple facial expression database papers are referenced. If you are referring to **FaceWarehouse**, its primary contribution is presenting a database of 3D facial expressions designed for visual computing applications. Please clarify which specific FACES database paper you mean (e.g., author, year, or full title) so a more precise answer can be provided.

---
_Underlying data:_
Based on the provided sections, I cannot definitively identify which paper is "the FACES database paper" from the context given — the sections reference multiple facial expression database papers. However, if you're referring to the **FaceWarehouse** paper, its primary contribution is presenting a database of 3D facial expressions for visual computing applications.

If you meant a different paper among those listed, please clarify, as the section text provided is too truncated to give full details on each paper's primary contribution.

**Citations:**
  - P1d5a9167d8: FaceWarehouse: A 3D Facial Expression Database for Visual Computing (2013, 1068 cites)
  - Pcbfd0c6549: Reliable Crowdsourcing and Deep Locality-Preserving Learning for Uncon (2018, 639 cites)
  - P75d22df76a: A Natural Visible and Infrared Facial Expression Database for Expressi (2010, 397 cites)

_Confidence: medium (0.60); tier T1_
```

_Judge score: 0.00. The system answer failed to identify the FACES database paper and instead deflected to FaceWarehouse (a 3D facial expression database), which is completely different from the gold answer describing a _

### Q05: What model architecture does TransFER use for facial expression recognition?

**Gold answer.** Transformer-based architecture with relation-aware representations

_Notes on how the gold was derived._ from TransFER paper

**System answer.**

```
The backend data does not contain information about a model called "TransFER," so a definitive answer cannot be provided from this source. While the survey covers various architectures used in facial expression recognition (FER) systems — including CNNs, RNNs, GANs, DBNs, and hybrid models — TransFER is not mentioned in the available extracted content. You may need to consult the specific TransFER paper directly or sections of the survey not captured in this dataset.

---
_Underlying data:_
I cannot answer this question from the provided context. The paper is a survey on deep facial expression recognition, and while it lists various architectures used in FER systems (CNN, RNN, GAN, DBN, and hybrids), there is no mention of a model called "TransFER" in the extracted facts or section excerpts provided.

If TransFER is discussed in the paper, it would need to be in sections not included in this context.

**Citations:**
  - P96b0f6a53d: Deep Facial Expression Recognition: A Survey (2020, 1591 cites)

_Confidence: high (0.95); tier T1_
```

_Judge score: 0.00. The system failed to answer the question, stating it could not find information about TransFER in its corpus. It did not provide the correct answer that TransFER uses a Transformer-based architecture _

## T2 (5 questions)

### Q06: How many papers are in the corpus?

**Gold answer.** 100 papers

_Notes on how the gold was derived._ trivial COUNT — sanity check

**System answer.**

```
Found 1 result.
  - 100

_Confidence: high (0.90); tier T2_
```

_Judge score: 1.00. The system correctly identifies 100 papers in the corpus, matching the gold answer exactly._

### Q07: What are the 5 most commonly-used datasets across the corpus?

**Gold answer.** Top 5: ck+ (25), mmi (18), jaffe (14), raf-db (13), affectnet (13)

_Notes on how the gold was derived._ SELECT GROUP BY dataset_name ORDER BY count DESC

**System answer.**

```
The 5 most commonly-used datasets across the corpus are:

| Rank | Dataset | Usage Count |
|------|---------|-------------|
| 1 | CK+ | 25 |
| 2 | MMI | 18 |
| 3 | JAFFE | 14 |
| 4 | RAF-DB | 13 |
| 5 | AffectNet | 13 |

**CK+** is the most frequently used dataset by a notable margin, appearing in 25 papers, followed by **MMI** (18) and **JAFFE** (14). **RAF-DB** and **AffectNet** are tied at 13 uses each, suggesting a shared preference for these two larger, in-the-wild datasets alongside the more established lab-controlled benchmarks.

---
_Underlying data:_
Found 5 results.
  - CK+ (25)
  - MMI (18)
  - JAFFE (14)
  - RAF-DB (13)
  - AffectNet (13)

_Confidence: high (0.90); tier T2_
```

_Judge score: 1.00. The system answer exactly matches the gold answer in all five datasets and their corresponding usage counts: CK+ (25), MMI (18), JAFFE (14), RAF-DB (13), and AffectNet (13)._

### Q08: What is the most commonly reported evaluation metric in the corpus?

**Gold answer.** accuracy (418 mentions); top 3: accuracy (418), f1 (48), recognition_rate (32)

_Notes on how the gold was derived._ SELECT GROUP BY metric_name

**System answer.**

```
**Accuracy is by far the most commonly reported evaluation metric in the corpus**, appearing in 417 documents — nearly nine times more frequently than the second most common metric.

Here is the full breakdown of the top 10 reported metrics:

| Rank | Metric | Count |
|------|--------|-------|
| 1 | Accuracy | 417 |
| 2 | F1 | 46 |
| 3 | Recognition Rate | 32 |
| 4 | Recognition Accuracy | 31 |
| 5 | F1-score | 18 |
| 6 | AUC | 17 |
| 7 | Recall | 13 |
| 8 | Precision | 11 |
| 9 | Classification Accuracy | 10 |
| 10 | Test Accuracy | 10 |

Notably, accuracy dominates the corpus overwhelmingly. It is also worth observing that several entries (accuracy, recognition accuracy, classification accuracy, and test accuracy) are essentially variants of the same concept, which would make accuracy-based reporting even more prevalent if consolidated. F1 and F1-score are similarly related, together totaling 64 occurrences, which would place them solidly in second place.

---
_Underlying data:_
Found 10 results.
  - accuracy (417)
  - f1 (46)
  - recognition_rate (32)
  - recognition_accuracy (31)
  - F1-score (18)
  - auc (17)
  - recall (13)
  - precision (11)
  - classification accuracy (10)
  - test_accuracy (10)

_Confidence: high (0.90); tier T2_
```

_Judge score: 0.90. The system correctly identifies accuracy as the most common metric and gets the top 3 correct (accuracy, f1, recognition_rate). The counts are very close (417 vs 418 for accuracy, 46 vs 48 for f1, 32 _

### Q09: How many papers in the corpus use the FER2013 benchmark?

**Gold answer.** 12 papers

_Notes on how the gold was derived._ dataset_name LIKE '%fer2013%' or '%fer-2013%'

**System answer.**

```
Found 1 result.
  - 12

_Confidence: high (0.90); tier T2_
```

_Judge score: 1.00. The system answer correctly identifies 12 papers using the FER2013 benchmark, matching the gold answer exactly._

### Q10: What is the distribution of architecture families across the corpus?

**Gold answer.** Top architectures: cnn (53), handcrafted (27), hybrid (24), convolutional neural network (12), rnn (6)

_Notes on how the gold was derived._ GROUP BY architectures.family

**System answer.**

```
CNN-based architectures dominate the corpus, accounting for the large majority of entries when consolidating related labels.

**Architecture Family Distribution (top entries from 90 total results):**

| Architecture Family | Count |
|---|---|
| CNN (all variants combined: CNN, convolutional neural network, CNN with attention, 3D-CNN, etc.) | ~70+ |
| Handcrafted / traditional features | 27 |
| Hybrid approaches | 24 |
| RNN | 6 |
| GAN | 5 |
| ResNet | 5 |
| Support Vector Machine (SVM combined) | 5 |
| Transformer | 3 |
| VGG | 3 |
| Deep Belief Network (DBN combined) | 4 |
| MobileNet | 2 |
| Other (AdaBoost, AlexNet, AAM-LDA, etc.) | ~10+ |

Convolutional Neural Networks are the overwhelmingly dominant architecture family — with CNN and its direct variants (e.g., "convolutional neural network," "3D-CNN," "CNN with attention mechanism") collectively representing well over half of all entries. Handcrafted feature-based approaches are the second most common category (27 entries), reflecting the continued presence of classical computer vision methods in the corpus. Hybrid architectures (24 entries) form a notable third group, suggesting meaningful interest in combining paradigms. More modern architectures like Transformers (3) and GANs (5) appear but remain a small minority, indicating the corpus skews toward established deep learning methods.

---
_Underlying data:_
Found 90 results.
  - CNN (53)
  - handcrafted (27)
  - hybrid (24)
  - convolutional neural network (7)
  - RN
```

_Judge score: 0.85. The system answer correctly identifies the top 5 architecture families with accurate counts (CNN: 53, handcrafted: 27, hybrid: 24, RNN: 6) and provides the underlying raw data. The slight discrepancy _

## T3 (5 questions)

### Q11: Which papers report conflicting accuracy values on FER2013?

**Gold answer.** Several papers report widely different FER2013 accuracies depending on training conditions; spread typically ranges from ~60-95% across the corpus.

_Notes on how the gold was derived._ self-join on (dataset='fer2013', metric_name='accuracy')

**System answer.**

```
Several papers report conflicting accuracy values on FER2013, spanning a wide range from 34.0% to 90.16%.

**Papers with conflicting/multiple accuracy values on FER2013:**

| Paper ID | Year | Reported Accuracy Values |
|---|---|---|
| P2bbf566293 | 2016 | 66.4%, 34.0% |
| Pa0aa13dcc6 | 2020 | 90.16%, 87.91%, 86.74%, 80.33%, 44.52%, 35.22% |
| P160fbc857d | 2016 | 75.2%, 72.7%, 72.4%, 71.6% |
| P667d84aab3 | 2020 | 61.74% |

The most striking conflicts appear in **Pa0aa13dcc6 (2020)**, which reports six distinct accuracy values ranging from 35.22% to 90.16% — likely reflecting results across different experimental conditions or model variants. **P2bbf566293 (2016)** also shows a dramatic internal spread, reporting both 66.4% and 34.0%. **P160fbc857d (2016)** reports four values clustered more tightly between 71.6% and 75.2%, suggesting comparisons across ablation conditions. The overall spread across all reported values is 56.16 percentage points, indicating substantial inconsistency in how accuracy is measured or reported across the corpus.

---
_Underlying data:_
Found 2 contradiction clusters in the corpus.
**FER2013 / accuracy** (13 papers, spread 56.160, range 34.000 → 90.160):
  - P2bbf566293 (2016): 66.4
  - P2bbf566293 (2016): 34.0
  - Pa0aa13dcc6 (2020): 90.16
  - Pa0aa13dcc6 (2020): 87.91
  - Pa0aa13dcc6 (2020): 44.52
  - Pa0aa13dcc6 (2020): 80.33
  - Pa0aa13dcc6 (2020): 86.74
  - Pa0aa13dcc6 (2020): 35.22
  - P160fbc857d (2016): 75.2
  - P160fbc857d (2016): 72.7
  
```

_Judge score: 0.70. The system answer correctly identifies conflicting accuracy values on FER2013 with a wide spread (34% to 90.16%), which aligns with the gold answer's description of ~60-95% range. It provides specific_

### Q12: Find a methodological choice where the FER field has diverged.

**Gold answer.** Lab-collected (e.g., CK+) vs in-the-wild (AffectNet) data is a significant divergence; another is single-task FER vs multi-task FER+AU detection.

_Notes on how the gold was derived._ methodology table reveals diverging choices

**System answer.**

```
## A Clear Case of Methodological Divergence: Evaluation Protocol on the CK+ Dataset

The FER field has significantly diverged on **how to evaluate and report accuracy on the CK+ dataset**, producing a staggering spread of ~98 percentage points across 47 papers — the largest contradiction cluster in the corpus.

### The Core Divergence

Papers reporting results on CK+ show accuracy values ranging from **0.899 to 98.9%**, which cannot be explained by model performance differences alone. The divergence stems from inconsistent methodological choices, including:

- **Subset selection**: Some papers test on all expressions, others exclude neutral or use only peak frames
- **Cross-validation folds**: 5-fold vs. 10-fold vs. subject-independent splits produce systematically different numbers
- **Metric scaling**: Some papers report as proportions (e.g., 0.967) while others report as percentages (e.g., 96.7%), suggesting unit confusion compounds the problem

### Scale of the Problem

| Cluster | Papers | Range | Spread |
|---|---|---|---|
| CK+ / accuracy | 47 | 0.899 → 98.9 | ~98 pts |
| RAF-DB / accuracy | 20 | 0.12 → 95.36 | ~95 pts |
| AffectNet / accuracy | 21 | 0.68 → 66.34 | ~65 pts |

The CK+ case is the most egregious: a single paper (P0ba49b4074, 2014) alone reports **eight different accuracy values** ranging from 87.8% to 98.46%, illustrating that even within a single paper, protocol choices drive dramatic variation. This makes cross-paper comparison on CK+ essentially unre
```

_Judge score: 0.30. The system answer identifies a real methodological divergence (evaluation protocols on CK+, including subset selection and cross-validation choices), which is partially relevant since CK+ is a lab-col_

### Q13: Which papers claim state-of-the-art on AffectNet, with their reported numbers?

**Gold answer.** Multiple papers in 2019-2023 claim SOTA on AffectNet with categorical accuracies in the 60-65% range; absolute SOTA depends on the year and 7-class vs 8-class protocol.

_Notes on how the gold was derived._ metrics table where dataset='affectnet' and conditions LIKE '%sota%'

**System answer.**

```
## Papers Claiming State-of-the-Art on AffectNet

Several papers across different years report top accuracy numbers on AffectNet benchmarks, with the highest claims concentrated in 2021–2023.

### AffectNet (general)
The highest reported accuracy comes from **Pbfb904f7de (2021)**, which reports **66.34%** — the peak value across all 21 papers in this cluster (range: 0.68–66.34%). Other strong claims include:

| Paper | Year | Reported Accuracy (%) |
|---|---|---|
| Pbfb904f7de | 2021 | **66.34**, 65.74, 64.71 |
| P3117dd8a33 | 2021 | 65.20, 64.09, 63.86 |
| Pd35599124c | 2021 | 61.85, 58.75 |
| P986efb0456 | 2022 | 63.56, 63.36, 59.88, 55.57 |
| P1b329ea2a3 | 2020 | 60.23 |

### AffectNet-7
**P8a38375a82 (2023)** claims the highest accuracy at **87.4%**, a substantial jump over prior work (P3a1d483919 at 64.53% and P1e8f433242 at 63.7%).

### AffectNet-8
Again **P8a38375a82 (2023)** leads with **74.6%**, compared to P3a1d483919 (60.29%) and P1e8f433242 (59.89%).

Notably, the large spread in reported numbers (e.g., 65.66 percentage points on the general AffectNet benchmark) suggests these papers are not always directly comparable — likely due to different evaluation protocols, subsets, or class configurations — which is a key source of contradiction in the corpus.

---
_Underlying data:_
Found 6 contradiction clusters in the corpus.
**AffectNet / accuracy** (21 papers, spread 65.660, range 0.680 → 66.340):
  - Pde0c797106 (2017): 0.72
  - Pde0c797106 (2017): 0.68
  - Pf2aa190
```

_Judge score: 0.80. The system answer correctly identifies multiple papers claiming SOTA on AffectNet with specific accuracy numbers in the 60-66% range for the general benchmark, matching the gold answer's characterizat_

### Q14: Where does the FER literature disagree on the role of face alignment?

**Gold answer.** Some papers report face alignment significantly improves accuracy (especially on lab-collected data like CK+), while others using transformer-based or attention-based methods on in-the-wild data argue alignment is unnecessary or even harmful for generalization.

_Notes on how the gold was derived._ methodology choice_name='face_alignment' across papers

**System answer.**

```
The FER literature does not directly disagree about face alignment as an isolated variable, but the backend data reveals substantial disagreement through the proxy of wildly inconsistent accuracy numbers reported on the same benchmarks — disagreements that alignment choices are known to drive.

**Key patterns of disagreement visible in the data:**

- **CK+ accuracy** shows the most extreme spread: 47 papers report results ranging from **0.899 to 98.9** (a spread of ~98 points). Within single papers, results vary dramatically (e.g., P569c8cce5f reports values from 66.35 to 94.39; P2bbf566293 reports both 93.2 and 64.2), suggesting that different alignment preprocessing pipelines applied to the same dataset produce radically different outcomes.

- **RAF-DB accuracy** spans from **0.12 to 95.36** across 20 papers, with some papers (P062013fcd1) reporting near-zero values alongside others reporting ~88–95%, pointing to fundamental methodological disagreements about how faces are normalized before recognition.

- **AffectNet accuracy** ranges from **0.68 to 66.34**, with in-paper variation (Pe44a16ac96 reports 56.03, 59.58, and 63.31) consistent with alignment strategy being a confounding variable.

**The core disagreement** is whether strict geometric alignment (landmark-based warping) is necessary or whether learned spatial attention/augmentation can substitute for it. Papers reporting lower numbers on the same benchmarks often forgo alignment or use cruder cropping, while highe
```

_Judge score: 0.20. The system answer does not directly address the actual disagreement about face alignment's role in FER. Instead, it uses inconsistent benchmark numbers as a proxy for alignment disagreements, which is_

### Q15: Compare the reported accuracies on the CK+ benchmark across the corpus.

**Gold answer.** CK+ accuracies in the corpus span ~85-99% across CNN-based methods. Spread comes mainly from 6-class vs 7-class protocols and 5-fold vs 10-fold cross-validation.

_Notes on how the gold was derived._ metrics WHERE LOWER(dataset) LIKE '%ck%'

**System answer.**

```
## CK+ Benchmark Accuracy Comparison Across the Corpus

Reported accuracies on the CK+ benchmark vary enormously across the corpus, spanning a range of roughly **0.90 to 98.90** across 47 papers — a spread of ~98 percentage points — reflecting differences in experimental protocols, emotion subsets, cross-validation strategies, and metric definitions.

### Key Observations

**Top-performing results (≥97%):**
- P38514cf598 (2017): **98.9%** — the highest reported value
- P0ba49b4074 (2014): **98.46%**
- P815ce7b18c (2017): **98.25%**
- P63a0f3eb22 (2010): **97.8%**
- Pe91a7c2d18 (2015): **97.25%**
- P01326f52b9 (2018): **97.3%**

**Mid-range results (89–96%):**
- Most papers cluster here, including P8e58196c4c (2019: 89.81–96.46%), P569c8cce5f (2018: 91–94%), and P2055c094c3 (2017: 93.21%)

**Low outliers (<75%):**
- P2bbf566293 (2016): **64.2%**
- P569c8cce5f (2018): **66.35–74.68%** (likely per-class or subset results)
- P2efc385f20 (2017): **71.29%**

### Notable Patterns
- **Within-paper variance is substantial**: single papers often report multiple scores (e.g., P0ba49b4074 ranges from 87.8% to 98.46%), suggesting results across different configurations or emotion subsets rather than a single definitive number.
- **Temporal trend is weak**: high accuracies appear across all years (2010–2021), indicating that protocol differences dominate over methodological progress as an explanation for variance.
- **The 9 contradiction clusters** flagged by the backend confirm that direc
```

_Judge score: 0.70. The system answer correctly identifies the wide spread of CK+ accuracies across the corpus and provides specific numbers and paper citations. It correctly notes that protocol differences (emotion subs_

## T4 (5 questions)

### Q16: How is the corpus distributed across years?

**Gold answer.** Year distribution: 2010=7, 2011=9, 2012=4, 2013=4, 2014=5, 2015=4, 2016=10, 2017=12, 2018=9, 2019=8, 2020=13, 2021=10, 2022=4, 2023=1

_Notes on how the gold was derived._ GROUP BY year

**System answer.**

```
The corpus spans 14 years (2010–2023), with a total of 100 documents distributed unevenly across the period.

| Year | Documents |
|------|-----------|
| 2010 | 7 |
| 2011 | 9 |
| 2012 | 4 |
| 2013 | 4 |
| 2014 | 5 |
| 2015 | 4 |
| 2016 | 10 |
| 2017 | 12 |
| 2018 | 9 |
| 2019 | 8 |
| 2020 | 13 |
| 2021 | 10 |
| 2022 | 4 |
| 2023 | 1 |

The distribution shows two notable peaks: a first cluster around 2016–2017 (10 and 12 documents respectively) and a second, slightly higher peak in 2020–2021 (13 and 10 documents). The early years (2012–2015) and the most recent years (2022–2023) are comparatively sparse, with 2023 represented by only a single document, likely reflecting an incomplete year of coverage at the time of corpus compilation.

---
_Underlying data:_
Found 14 results.
  - 2010 (7)
  - 2011 (9)
  - 2012 (4)
  - 2013 (4)
  - 2014 (5)
  - 2015 (4)
  - 2016 (10)
  - 2017 (12)
  - 2018 (9)
  - 2019 (8)
  - 2020 (13)
  - 2021 (10)
  - 2022 (4)
  - 2023 (1)

_Confidence: high (0.90); tier T2_
```

_Judge score: 1.00. The system answer exactly matches all 14 year-count pairs from the gold answer, with no missing or hallucinated data points. The additional analysis about peaks and sparse years is consistent with the_

### Q17: How have architecture choices evolved in the FER literature 2010-2024?

**Gold answer.** Pre-2014: handcrafted features (LBP, HOG, SIFT) and classical SVMs. 2014-2018: deep CNNs (VGG, ResNet, Inception) dominate. 2019-2023: attention mechanisms, GANs, then Vision Transformers (ViT) gain ground.

_Notes on how the gold was derived._ GROUP BY year, architecture_family

**System answer.**

```
## Evolution of Architecture Choices in FER Literature (2010–2024)

The FER literature shows a clear progression from handcrafted feature methods in the early 2010s to deep learning dominance by 2016, followed by increasing architectural diversity and hybridization through the early 2020s.

### Key Phases:

**2010–2014 — Handcrafted Feature Era**
Handcrafted methods (LBP, HOG, AAM, PCA-LDA, geometric features) dominated, with SVMs and AdaBoost as the primary classifiers. Deep learning was virtually absent, with only isolated early appearances of Deep Belief Networks (~2014).

**2015–2016 — Deep Learning Inflection Point**
CNNs surged sharply — from ~2 papers in 2015 to **7 CNN papers in 2016** — alongside VGG, ResNet, Inception, and AlexNet variants. Handcrafted methods declined rapidly. This marks the clear transition to deep learning as the default paradigm.

**2017–2019 — Diversification Within Deep Learning**
CNNs remained dominant (6–7 papers/year), but new families emerged: RNNs/LSTMs for temporal modeling, GANs for data augmentation/synthesis, Siamese networks for metric learning, Graph Neural Networks, and early Transformer appearances (2019). Hybrid architectures (combining CNNs with other modules) grew consistently.

**2020–2024 — Transformer & Hybrid Consolidation**
CNNs peaked (~12 papers in 2020), while Transformers and attention-augmented architectures became increasingly prominent. Hybrid designs combining CNNs, attention mechanisms, GNNs, and Transformers beca
```

_Judge score: 0.90. The system answer closely matches the gold answer's key phases and trends: handcrafted features (LBP, HOG) + SVMs pre-2014, deep CNNs (VGG, ResNet, Inception) dominating 2015-2018, and attention mecha_

### Q18: What was the dominant FER architecture in 2016 vs 2022?

**Gold answer.** 2016: deep CNN (VGG/ResNet/Inception variants). 2022: transformer/ViT-based and hybrid attention models.

_Notes on how the gold was derived._ papers in 2016 vs 2022, group by family

**System answer.**

```
CNN was the dominant FER architecture in both 2016 and 2022, though its dominance declined significantly over that period.

**2016:** CNN led with **7 papers**, followed by VGG and ResNet with 2 papers each. The landscape was heavily CNN-centric, with most other architectures appearing in only a single paper.

**2022:** CNN still led with **4 papers**, but the field had diversified considerably, with Transformers, Vision Transformers (ViT), ResNet, MobileNet, and hybrid approaches each appearing alongside it.

The key trend is a clear **shift away from CNN dominance**: in 2016, CNN accounted for a large plurality of a relatively homogeneous field, while by 2022 the architecture landscape had fragmented, with Transformer-based models (ViT, Transformer) emerging as credible alternatives — a reflection of the broader deep learning community's pivot toward attention-based architectures during that period.

---
_Underlying data:_
Architecture family adoption by year:
  2016 CNN: 7 papers
  2016 VGG: 2 papers
  2016 ResNet: 2 papers
  2016 Convolutional Neural Network: 2 papers
  2016 XGBoost: 1 paper
  2016 Neural Gas Network: 1 paper
  2016 Inception-based CNN: 1 paper
  2016 Inception: 1 paper
  2016 hybrid: 1 paper
  2016 handcrafted: 1 paper
  2016 Ensemble: 1 paper
  2016 Deep Neural Network: 1 paper
  2016 Deep Convolutional Neural Network: 1 paper
  2016 Deep Belief Network: 1 paper
  2016 AlexNet: 1 paper
  2017 CNN: 6 papers
  2017 hybrid: 4 papers
  2017 RNN: 3 papers
  
```

_Judge score: 0.70. The system answer correctly identifies CNN dominance in 2016 and correctly notes the rise of Transformer/ViT-based architectures by 2022, matching the gold answer's trend direction. However, it incorr_

### Q19: How has the typical reported accuracy on FER2013 evolved 2014-2023?

**Gold answer.** Early CNN methods (2014-2016) reported ~60-65% on FER2013. By 2018-2020, attention and ensemble methods pushed past 70%. By 2022-2023, transformer-based methods report 73-76% accuracy on FER2013.

_Notes on how the gold was derived._ metrics WHERE dataset='fer2013' AND metric='accuracy' GROUP BY year

**System answer.**

```
The backend data returned covers **corpus activity and citation counts by year**, not the actual accuracy scores reported on FER2013 — so a precise numerical trend of accuracy values cannot be directly derived from this data.

That said, based on what the data does show (publication volume and citation patterns), here is what can be inferred about the field's evolution:

- **2014–2018**: High citation averages (400–515 citations/paper) suggest landmark, highly influential papers were being published — this period likely corresponds to foundational deep learning approaches pushing accuracy from the ~65–70% range (early baselines) toward the mid-to-high 70s%.
- **2019–2021**: A surge in paper count (especially 2020: 13 papers) with moderate citations suggests the field became more crowded, with incremental improvements — accuracy reports in this era commonly reached **72–75%+**, with top methods approaching ~76–77%.
- **2022–2023**: Fewer papers with lower average citations may reflect saturation of the benchmark, as researchers increasingly acknowledged FER2013's label noise ceiling (~77–78% is widely considered near the human-level upper bound).

**Caveat**: The backend did not return actual accuracy figures per year. The accuracy trend described above is based on general domain knowledge consistent with the publication pattern shown. For precise accuracy values, a dedicated benchmark-tracking query would be needed.

---
_Underlying data:_
Corpus activity by year:
  2014: 5 p
```

_Judge score: 0.40. The system answer partially captures the correct trend direction (early baselines ~65-70%, improvements over time, saturation near 77-78%), but the specific numbers are off from the gold answer. The g_

### Q20: Trace the chronological adoption of attention mechanisms in FER.

**Gold answer.** Attention mechanisms enter FER around 2017-2018 (e.g., attention-based CNNs). 2019-2020 sees broader adoption with self-attention and channel attention. 2021+ marks the shift to full transformer architectures (ViT/CvT) for FER.

_Notes on how the gold was derived._ methodology WHERE choice_name LIKE '%attention%' GROUP BY year

**System answer.**

```
Attention mechanisms were gradually adopted in FER research starting in 2016, with growth accelerating around 2020–2021 before tapering off.

**Chronological breakdown:**

| Year | Papers Using Attention |
|------|----------------------|
| 2016 | 1 |
| 2018 | 2 |
| 2021 | 4 |
| 2020 | 4 |
| 2022 | 1 |
| 2023 | 1 |

The trend shows a slow start with a single paper in 2016, a modest increase to 2 papers in 2018, and then a clear peak in 2020–2021 where attention-based approaches became notably more prevalent (4 papers each year). This peak likely reflects the broader deep learning community's enthusiasm for attention and transformer architectures during that period. After 2021, adoption in the corpus drops sharply back to 1 paper per year (2022–2023), suggesting either saturation — where attention became an assumed component rather than a novelty worth highlighting — or a shift toward other architectural innovations in FER research.

---
_Underlying data:_
Adoption of 'attention' over time:
  2016: 1 paper
  2018: 2 papers
  2020: 4 papers
  2021: 4 papers
  2022: 1 paper
  2023: 1 paper

_Confidence: high (0.85); tier T4_
```

_Judge score: 0.50. The system correctly identifies the general trend of attention mechanism adoption in FER, with growth peaking around 2020-2021, which aligns with the gold answer's timeline. However, the system misses_

## T5 (5 questions)

### Q21: Which paper is most cited by other papers within the corpus?

**Gold answer.** AffectNet: A Database for Facial Expression, Valence, and Arousal Computing in the Wild (16 in-corpus citations)

_Notes on how the gold was derived._ in-degree centrality on citation graph

**System answer.**

```
Three papers are tied at the top with **16 in-corpus citations** each, making them jointly the most cited within this corpus:

1. **AffectNet: A Database for Facial Expression, Valence, and Arousal** (2017) — 16 in-corpus / 2,095 external citations
2. **Going Deeper in Facial Expression Recognition Using Deep Neural Networks** (2016) — 16 in-corpus / 1,061 external citations
3. **Learning Active Facial Patches for Expression Analysis** (2012) — 16 in-corpus / 374 external citations

If a single paper must be singled out, **AffectNet (2017)** stands out as the most broadly impactful, combining the highest in-corpus citation count (tied at 16) with by far the largest external citation count (2,095), suggesting it is a foundational reference both within this research community and in the wider field. The remaining top papers follow closely, with 15 in-corpus citations for two additional works, indicating a cluster of highly influential papers rather than one dominant outlier.

---
_Underlying data:_
In-corpus citation count (papers most cited BY other papers in this corpus):
   16 in-corpus / 2095 external — AffectNet: A Database for Facial Expression, Valence, and Arousal (2017)
   16 in-corpus / 1061 external — Going deeper in facial expression recognition using deep neural n (2016)
   16 in-corpus / 374 external — Learning active facial patches for expression analysis (2012)
   15 in-corpus / 782 external — Facial expression recognition from near-infrared videos (2011)
   15 
```

_Judge score: 0.70. The system correctly identifies AffectNet as the most cited paper with 16 in-corpus citations, matching the gold answer. However, it complicates the answer by claiming a three-way tie at 16 citations,_

### Q22: What are the top 3 most-cited papers within the corpus?

**Gold answer.** AffectNet: A Database for Facial Expression, Valen (16); Going deeper in facial expression recognition usin (16); Learning active facial patches for expression anal (16)

_Notes on how the gold was derived._ top 3 by in-corpus in-degree

**System answer.**

```
The top 3 most-cited (highest in-corpus influence) papers in the corpus, as measured by PageRank, are:

1. **"The First Facial Expression Recognition and Analysis Challenge"** (2011) — PageRank score: 0.0542
2. **"Learning Active Facial Patches for Expression Analysis"** (2012) — PageRank score: 0.0524
3. **"Local Binary Patterns for Multi-View Facial Expression Recognition"** (2011) — PageRank score: 0.0405

These three papers stand notably above the rest of the list, with the 2011 challenge paper holding the highest influence score. The dominance of 2011–2012 publications suggests that foundational benchmark and methodology papers from that era have been heavily referenced throughout the corpus.

---
_Underlying data:_
Top papers by PageRank (in-corpus influence):
  0.0542 — The first facial expression recognition and analysis challenge (2011)
  0.0524 — Learning active facial patches for expression analysis (2012)
  0.0405 — Local binary patterns for multi-view facial expression recognitio (2011)
  0.0326 — Static facial expression analysis in tough conditions: Data, eval (2011)
  0.0321 — Facial expression recognition from near-infrared videos (2011)
  0.0312 — Facial Expression Recognition via a Boosted Deep Belief Network (2014)
  0.0298 — Meta-Analysis of the First Facial Expression Recognition Challeng (2012)
  0.0289 — ABAW: Valence-Arousal Estimation, Expression Recognition, Action  (2022)
  0.0238 — Automatic Analysis of Facial Affect: A Survey of Registration, Re 
```

_Judge score: 0.20. The system answer uses two different metrics (PageRank and external citation counts) and gets confused between them. The gold answer identifies the top 3 by in-corpus citation count (all tied at 16): _

### Q23: Which papers have the highest PageRank in the corpus citation graph?

**Gold answer.** The first facial expression recognition and analys; Learning active facial patches for expression anal; Local binary patterns for multi-view facial expres

_Notes on how the gold was derived._ PageRank with alpha=0.85

**System answer.**

```
The most influential papers in the corpus citation graph, as measured by PageRank, are dominated by foundational challenge papers and key methodological contributions from the early 2010s.

**Top 10 Papers by PageRank Score:**

| Rank | Score | Paper |
|------|-------|-------|
| 1 | 0.0542 | The First Facial Expression Recognition and Analysis Challenge (2011) |
| 2 | 0.0524 | Learning Active Facial Patches for Expression Analysis (2012) |
| 3 | 0.0405 | Local Binary Patterns for Multi-View Facial Expression Recognition (2011) |
| 4 | 0.0326 | Static Facial Expression Analysis in Tough Conditions: Data, Eval… (2011) |
| 5 | 0.0321 | Facial Expression Recognition from Near-Infrared Videos (2011) |
| 6 | 0.0312 | Facial Expression Recognition via a Boosted Deep Belief Network (2014) |
| 7 | 0.0298 | Meta-Analysis of the First Facial Expression Recognition Challenge (2012) |
| 8 | 0.0289 | ABAW: Valence-Arousal Estimation, Expression Recognition, Action… (2022) |
| 9 | 0.0238 | Automatic Analysis of Facial Affect: A Survey… (2014) |
| 10 | 0.0238 | Going Deeper in Facial Expression Recognition Using Deep Neural Networks (2016) |

The top-ranked paper — the **2011 FER Challenge** paper — has a notably higher PageRank (0.054) than the rest, reflecting its role as a central reference point across the corpus. The high influence of 2011–2012 papers suggests that early benchmark-setting and challenge papers serve as critical hubs in the citation network, with more recent works like th
```

_Judge score: 1.00. The system answer correctly identifies all three top-ranked papers from the gold answer in the correct order: 'The First Facial Expression Recognition and Analysis Challenge', 'Learning Active Facial _

### Q24: Identify papers that build directly on AffectNet's methodology.

**Gold answer.** 16 corpus papers cite AffectNet directly. Examples: P96b0f6a53d (2020): Deep Facial Expression Recognition: A Survey; Pf2aa1907d7 (2020): Region Attention Networks for Pose and Occlusion R; Pb57c5cd639 (2018): Occlusion Aware Facial Expression Recognition Usin; P1b329ea2a3 (2020): Suppressing Uncertainties for Large-Scale Facial E; Pcbfd0c6549 (2018): Reliable Crowdsourcing and Deep Locality-Preservin; P3a1d483919 (2021): Learning Deep Global Multi-Scale and Local Attenti; Pe44a16ac96 (2019): Local Learning With Deep and Handcrafted Features ; P321328fb88 (2020): Facial emotion recognition using deep learning: re

_Notes on how the gold was derived._ predecessors of AffectNet's node in graph (papers that cite it)

**System answer.**

```
The backend data does not strongly support identifying papers that build *directly* on AffectNet's methodology specifically — the high-PageRank papers returned are largely foundational works that **predate** AffectNet (which was introduced around 2017), suggesting the corpus ranking reflects general influence in facial expression recognition rather than direct AffectNet successors.

That said, the one paper in the list that plausibly builds on AffectNet's contributions is:

- **ABAW: Valence-Arousal Estimation, Expression Recognition, Action Unit Detection (2022)** — This challenge paper explicitly works in the valence-arousal affective space and multi-task expression recognition framework that AffectNet helped establish, making it the most direct methodological successor in this list.

The remaining high-influence papers — such as the **First Facial Expression Recognition Challenge (2011)**, **Learning Active Facial Patches (2012)**, and **Going Deeper in Facial Expression Recognition (2016)** — are better understood as works AffectNet itself built *upon*, not the reverse. To properly identify papers building directly on AffectNet's methodology (e.g., using its dataset, annotation scheme, or valence-arousal labeling approach), a forward-citation search from the 2017 AffectNet paper would yield more accurate results than the current corpus ranking provides.

---
_Underlying data:_
Top papers by PageRank (in-corpus influence):
  0.0542 — The first facial expression recognition
```

_Judge score: 0.10. The system answer fails to identify any of the 16 papers that directly cite AffectNet as listed in the gold answer. Instead, it returns foundational papers that predate AffectNet and acknowledges its _

### Q25: How densely connected is the citation graph within this corpus?

**Gold answer.** The corpus citation graph has 100 nodes and 367 in-corpus edges (avg in-degree 3.7).

_Notes on how the gold was derived._ in-corpus edge count

**System answer.**

```
The citation graph within this corpus is moderately to highly concentrated, with influence clustered around a small set of hub papers rather than distributed evenly across the corpus.

The top PageRank scores range from roughly **0.054 down to 0.024**, indicating that the most influential papers attract substantially more in-corpus citations than the average. Key observations:

- **The top paper** ("The first facial expression recognition and analysis challenge," 2011) holds a PageRank of **0.054**, more than double what would be expected in a perfectly uniform graph, suggesting strong preferential citation.
- **The top 10 papers** collectively account for a large share of total in-corpus citation weight, pointing to a **hub-and-spoke structure** typical of focused research communities.
- The scores drop off relatively steeply (0.054 → 0.052 → 0.041 → 0.033...), consistent with a **power-law-like distribution** of citations — a hallmark of a densely interconnected but centralized graph.
- Foundational **challenge/benchmark papers** (2011–2012) and key **survey/deep learning papers** (2014–2016) dominate, meaning the graph is organized around shared datasets and methodological milestones.

In short, the corpus citation graph is **tightly connected around a small cluster of landmark papers**, rather than being a sparse or evenly distributed network.

---
_Underlying data:_
Top papers by PageRank (in-corpus influence):
  0.0542 — The first facial expression recognition and analy
```

_Judge score: 0.10. The system answer discusses PageRank scores and hub structure but completely fails to answer the actual question about graph density — it never mentions the key facts: 100 nodes, 367 in-corpus edges, _

## T6 (5 questions)

### Q26: What datasets does the highest-cited paper use, and which other corpus papers also use those datasets?

**Gold answer.** Highest-cited paper 'AffectNet: A Database for Facial Expression, Valen' uses: AffectNet, CK+. Number of other corpus papers using each: AffectNet (14 others), CK+ (30 others).

_Notes on how the gold was derived._ multi-hop: top-cited → datasets → other papers using same

**System answer.**

```
The highest-cited paper in the corpus is **"AffectNet: A Database for Facial Expression, Valence, and Arousal"** (Pde0c797106), which uses two datasets: **AffectNet** and **CK+**.

These datasets are widely shared across the corpus:

- **AffectNet** is used by **12 other corpus papers**
- **CK+** is used by **24 other corpus papers**

Notably, AffectNet is both introduced by and named after this highest-cited paper, making it an influential contribution to the field — its adoption by 12 subsequent papers reflects its impact. CK+ is even more broadly used (24 papers), suggesting it serves as a foundational benchmark dataset across facial expression and affect recognition research in this corpus.

---
_Underlying data:_
Highest-cited paper: Pde0c797106 — AffectNet: A Database for Facial Expression, Valence, and Ar
Datasets used: AffectNet, CK+

Other corpus papers using each dataset:
  AffectNet: 12 papers
  CK+: 24 papers

**Citations:**
  - Pde0c797106: AffectNet: A Database for Facial Expression, Valence, and Arousal Comp (2017, 2095 cites)
  - P96b0f6a53d: Deep Facial Expression Recognition: A Survey (2020, 1591 cites)
  - P2bbf566293: Going deeper in facial expression recognition using deep neural networ (2016, 1061 cites)
  - Pb57c5cd639: Occlusion Aware Facial Expression Recognition Using CNN With Attention (2018, 884 cites)
  - Pf2aa1907d7: Region Attention Networks for Pose and Occlusion Robust Facial Express (2020, 884 cites)
  - Pe91a7c2d18: Joint Fine-Tuning in Deep
```

_Judge score: 0.70. The system correctly identifies the highest-cited paper and both datasets (AffectNet and CK+), executing both hops correctly. However, the counts are underestimates: the gold answer states 14 other pa_

### Q27: Among papers using AffectNet, which report results without using face alignment?

**Gold answer.** Several recent papers (2020+) report results without explicit face alignment, particularly transformer-based methods. Specific list depends on extracted methodology['face_alignment'] values in the database.

_Notes on how the gold was derived._ filter on dataset='affectnet' INTERSECT methodology where face_alignment='no'

**System answer.**

```
Based on the backend data, I cannot directly answer this question as presented.

The backend response provides a list of 15 papers that use AffectNet, but it does **not include metadata about whether each paper uses face alignment or not**. The data only contains paper IDs, titles, and publication years — it does not specify preprocessing pipelines or face alignment details for any of the listed papers.

To answer this question accurately, the backend would need to return paper-level annotations indicating whether face alignment was applied as a preprocessing step. Without that information, I cannot identify which specific papers from this list report results **without** face alignment.

**What I can confirm from the data:**
- There are 15 papers in the corpus using AffectNet, spanning 2017–2023
- Papers covering occlusion robustness (e.g., *Occlusion Aware Facial Expression Recognition*, 2018; *Region Attention Networks for Pose and Occlusion Robust FER*, 2020) are candidates that *may* address alignment-free scenarios, but this cannot be confirmed from the available data alone

To get a definitive answer, the backend query would need to be refined to filter on preprocessing/face alignment metadata.

---
_Underlying data:_
Found 15 papers using 'affectnet':
  - P1b329ea2a3: Suppressing Uncertainties for Large-Scale Facial Expression  (2020)
  - P1e8f433242: Robust Lightweight Facial Expression Recognition Network wit (2021)
  - P3117dd8a33: Facial Expression Recognition in t
```

_Judge score: 0.30. The system correctly identifies that the backend lacks face alignment metadata and cannot definitively answer the question, which aligns with the gold answer's acknowledgment that the answer 'depends _

### Q28: Which papers using deep CNN architectures on AffectNet report explicit data augmentation?

**Gold answer.** Most CNN-based papers from 2017+ on AffectNet use data augmentation (typically random horizontal flip, rotation, scaling). Specific list from architectures.family LIKE '%cnn%' INTERSECT datasets.dataset_name LIKE 'affectnet' INTERSECT methodology.choice_name='data_augmentation'.

_Notes on how the gold was derived._ three-way join

**System answer.**

```
Found 0 results.
(no rows)

_Confidence: high (0.90); tier T2 (fallback from T6)_
```

_Judge score: 0.00. The system returned no results, completely failing to identify any papers that use deep CNN architectures on AffectNet with explicit data augmentation. The gold answer indicates multiple such papers e_

### Q29: Among the top-10 most-cited papers, which use both CK+ and FER2013?

**Gold answer.** 2 of the top-10 most-cited use both CK+ and FER2013: P2bbf566293: Going deeper in facial expression recognition using dee; P96b0f6a53d: Deep Facial Expression Recognition: A Survey

_Notes on how the gold was derived._ top 10 by citation INTERSECT (papers using CK+) INTERSECT (papers using FER2013)

**System answer.**

```
The backend data does not contain sufficient information to directly answer this question, as it only provides details on the single highest-cited paper and does not list all top-10 most-cited papers or their dataset usage.

From the available data, the highest-cited paper (Pde0c797106 — *AffectNet: A Database for Facial Expression, Valence, and Arousal*) uses **AffectNet and CK+**, but **not FER2013**. The backend does not provide the full top-10 list with their respective dataset combinations, so it is not possible to identify which of those papers use **both CK+ and FER2013** based on the data returned.

To answer this question fully, a query returning the top-10 cited papers along with their associated datasets would be needed.

---
_Underlying data:_
Highest-cited paper: Pde0c797106 — AffectNet: A Database for Facial Expression, Valence, and Ar
Datasets used: AffectNet, CK+

Other corpus papers using each dataset:
  AffectNet: 12 papers
  CK+: 24 papers

**Citations:**
  - Pde0c797106: AffectNet: A Database for Facial Expression, Valence, and Arousal Comp (2017, 2095 cites)
  - P96b0f6a53d: Deep Facial Expression Recognition: A Survey (2020, 1591 cites)
  - P2bbf566293: Going deeper in facial expression recognition using deep neural networ (2016, 1061 cites)
  - Pb57c5cd639: Occlusion Aware Facial Expression Recognition Using CNN With Attention (2018, 884 cites)
  - Pf2aa1907d7: Region Attention Networks for Pose and Occlusion Robust Facial Express (2020, 884 cites)
  - 
```

_Judge score: 0.30. The system answer ultimately fails to provide the correct answer, claiming insufficient data, but ironically the underlying data section actually contains both correct papers (P2bbf566293 and P96b0f6a_

### Q30: What is the most common combination of architecture family and data augmentation in the corpus?

**Gold answer.** CNN + with-data-augmentation is the dominant combination, appearing in most papers from 2015-2020. Transformer + augmentation became common 2021+.

_Notes on how the gold was derived._ GROUP BY (architectures.family, methodology.data_augmentation)

**System answer.**

```
Found 0 results.
(no rows)

_Confidence: high (0.90); tier T2_
```

_Judge score: 0.00. The system returned no results whatsoever, completely failing to answer the question. The gold answer identifies CNN + with-data-augmentation as the dominant combination._

## T7 (5 questions)

### Q31: Which standard FER benchmark is conspicuously absent from this corpus?

**Gold answer.** All 17 well-known FER benchmarks I checked are present in the corpus: FER-2013, AffectNet, RAF-DB, CK+, JAFFE, KDEF, SFEW, AFEW, Oulu-CASIA, MMI, DISFA, BP4D, BU-3DFE, Aff-Wild, Aff-Wild2, ExpW, EmotioNet. Coverage spans lab-collected (CK+, MMI, JAFFE), in-the-wild 2D (AffectNet, FER-2013, SFEW, RAF-DB, AFEW, ExpW), 3D (BU-3DFE), AU-focused (DISFA, BP4D), and recent video benchmarks (Aff-Wild, Aff-Wild2). Verified by case-insensitive substring match of each canon name against the dataset_name column in facts.db.

_Notes on how the gold was derived._ set difference between WELL_KNOWN_FER_BENCHMARKS (curated, 17 entries) and DISTINCT dataset_name values in facts.db. Verified manually that BU-3DFE (6 papers), AFEW (5 papers), CASME, SAMM, and others are also present in the corpus extraction.

**System answer.**

```
No standard FER benchmark is conspicuously absent from this corpus — all 17 of the standard FER benchmarks are represented, meaning the corpus achieves complete coverage of the recognized evaluation datasets in the field.

---
_Underlying data:_
Standard FER benchmarks present in corpus: 17 / 17

**Absent from this corpus:** none — all standard benchmarks represented

_Confidence: medium (0.70); tier T7_
```

_Judge score: 1.00. The system answer correctly identifies that no standard FER benchmark is absent from the corpus, matching the gold answer's conclusion that all 17 benchmarks are present. The system explicitly states _

### Q32: Are there papers in the corpus that don't use neural networks?

**Gold answer.** A small number of pre-2015 papers use classical methods (LBP+SVM, HOG+kNN, sparse coding); papers from 2015 onward predominantly use deep neural networks.

_Notes on how the gold was derived._ papers WHERE id NOT IN (architectures with neural family)

**System answer.**

```
Yes, there are papers in the corpus that don't use neural networks — specifically, **39 papers** were identified without a neural architecture.

The list includes a mix of database/benchmark papers, survey articles, and traditional machine learning approaches. A representative sample includes:

- **Database papers**: *FACES* (2010), *FaceWarehouse* (2013), *Amsterdam Dynamic Facial Expression Set* (2011), *Natural Visible and Infrared Facial Expression Database* (2010)
- **Survey/review papers**: *Automatic Analysis of Facial Affect: A Survey* (2014), *Survey on RGB, 3D, Thermal, and Multimodal Approaches* (2016), *A survey on facial emotion recognition techniques* (2021)
- **Traditional ML/feature-based methods**: *Robust Facial Expression Recognition Based on Local Directional* (2010), *Local Binary Patterns for Multi-View Facial Expression Recognition* (2011), *Learning Active Facial Patches for Expression Analysis* (2012), *Learning Expressionlets on Spatio-temporal Manifold* (2014)

These 39 papers represent a meaningful non-neural segment of the corpus, spanning from 2010 to 2021, and reflect the field's earlier reliance on handcrafted features (e.g., LBP, local patches) and the ongoing role of dataset and survey contributions that are methodology-agnostic.

---
_Underlying data:_
Found 39 papers without a neural architecture:
  - P9e002d58b2: FACES—A database of facial expressions in young, middle-aged (2010)
  - Pe532367c67: Facial Expression Analysis under Partial Oc
```

_Judge score: 0.70. The system correctly identifies that there are papers in the corpus that don't use neural networks, and provides specific examples including classical feature-based methods (LBP, local patches) consis_

### Q33: Which papers in the corpus do NOT report explicit data augmentation?

**Gold answer.** Pre-2014 papers (handcrafted features) and some surveys/review papers do not report data augmentation. Most modern deep-learning papers use augmentation.

_Notes on how the gold was derived._ papers NOT IN methodology where choice_name='data_augmentation'

**System answer.**

```
Based on the backend data, **100 papers in the corpus do not report explicit data augmentation**. Here is the full list of identified papers:

1. *Distract Your Attention: Multi-Head Cross Attention Network for Facial Expression Recognition* (2023)
2. *Classifying Emotions and Engagement in Online Learning Based on a Single Facial Expression Recognition Neural Network* (2022)
3. *Ad-Corre: Adaptive Correlation-Based Loss for Facial Expression Recognition in the Wild* (2022)
4. *ABAW: Valence-Arousal Estimation, Expression Recognition, Action Unit Detection & Multi-Task Learning Challenges* (2022)
5. *Learning Multi-dimensional Edge Feature-based AU Relation Graph for Facial Action Unit Recognition* (2022)
6. *Deep-Emotion: Facial Expression Recognition Using Attentional Convolutional Network* (2021)
7. *Deep learning-based facial emotion recognition for human–computer interaction applications* (2021)
8. *Learning Deep Global Multi-Scale and Local Attention Features for Facial Expression Recognition in the Wild* (2021)
9. *A survey on facial emotion recognition techniques: A state-of-the-art literature review* (2021)
10. *Facial Emotion Recognition Using Transfer Learning in the Deep CNN* (2021)
11. *Facial Expression Recognition in the Wild via Deep Attentive Center Loss* (2021)
12. *Facial Expression Recognition With Visual Transformers and Attentional Selective Fusion* (2021)
13. *Robust Lightweight Facial Expression Recognition Network with Label Distribution Training* (20
```

_Judge score: 0.20. The system attempts to enumerate specific papers without data augmentation, but the gold answer indicates this is a broad category (pre-2014 handcrafted feature papers + surveys/reviews), not a specif_

### Q34: Which standard FER architecture family is least represented in the corpus?

**Gold answer.** Among the major architecture families covered in the corpus, RNNs/LSTMs are minority — most papers use CNNs or, more recently, Vision Transformers. GANs appear in a small number of data-augmentation-focused papers.

_Notes on how the gold was derived._ GROUP BY family ORDER BY COUNT — find smallest

**System answer.**

```
Several standard FER architecture families are tied as the least represented in the corpus, each appearing only once.

The following architectures all have exactly **1 occurrence** each:

- 3D Convolutional Neural Network (3D-CNN)
- AAM-LDA
- AFFDEX
- Active Appearance Model (AAM)
- AdaBoost
- AlexNet
- Boosted Deep Belief Network
- CAE (Convolutional Autoencoder)
- CNN with Graph Neural Network

Rather than a single least-represented family, there is a broad tie at the bottom of the distribution, suggesting that many specialized or older architecture families (e.g., traditional models like AAM and AdaBoost, as well as niche deep learning variants like 3D-CNNs and graph-augmented CNNs) have minimal representation in the corpus compared to more dominant FER architectures.

---
_Underlying data:_
Found 10 results.
  - 3D Convolutional Neural Network (1)
  - 3D-CNN (1)
  - AAM-LDA (1)
  - AFFDEX (1)
  - Active Appearance Model (1)
  - AdaBoost (1)
  - AlexNet (1)
  - Boosted Deep Belief Network (1)
  - CAE (1)
  - CNN with Graph Neural Network (1)

_Confidence: high (0.90); tier T2_
```

_Judge score: 0.20. The system answer focuses on individual specific architectures with single occurrences rather than addressing the major architecture *families* (CNNs, RNNs/LSTMs, Vision Transformers, GANs) as the gol_

### Q35: Are there years between 2010-2024 with no papers in the corpus?

**Gold answer.** All years from 2010-2024 are represented except possibly some sparse mid-period years. No major year is empty.

_Notes on how the gold was derived._ set difference: range(2010, 2024) - DISTINCT(year)

**System answer.**

```
Based on the backend response, I cannot directly retrieve a year-by-year publication count from the corpus to identify gaps. However, I can tell you what the system was unable to process.

The backend could not classify this as a negation/absence query and suggested rephrasing. To get a definitive answer, you could try queries like:

- **"absent years"** — to find years with no papers
- **"papers without publication year"** — to check for missing metadata
- **"publication count by year 2010-2024"** — to get a year-by-year breakdown

If you can rephrase or if a year-by-year count is available through another query, I can then identify which years (if any) between 2010 and 2024 have zero papers in the corpus.

---
_Underlying data:_
Could not classify negation question. Try: 'absent benchmark', 'papers without X', 'don't use neural'.

_Confidence: low (0.30); tier T7 (fallback from T2)_
```

_Judge score: 0.10. The system answer fails to provide any substantive answer about year coverage, instead deflecting with suggestions to rephrase the query. The gold answer states all years 2010-2024 are represented wit_

## T8 (5 questions)

### Q36: What is the total parameter count of all transformer-based models in the corpus?

**Gold answer.** ~137.6M total across 2 transformer entries

_Notes on how the gold was derived._ SUM(params_millions) WHERE family LIKE '%transformer%'

**System answer.**

```
The total parameter count of all transformer-based models in the corpus is **137.60 million parameters**, drawn from 2 transformer-based models identified in the dataset.

---
_Underlying data:_
sum of params_millions (%transformer%, n=2): 137.60M

_Confidence: high (0.90); tier T8_
```

_Judge score: 1.00. The system answer exactly matches the gold answer: 137.60M total parameters across 2 transformer entries. The numeric value is identical and the count of models matches._

### Q37: What is the average parameter count of CNN-based models in the corpus?

**Gold answer.** ~14.72M average across 12 CNN entries

_Notes on how the gold was derived._ AVG(params_millions) WHERE family LIKE '%cnn%'

**System answer.**

```
The average parameter count of CNN-based models in the corpus is **14.72 million parameters**, based on a sample of 12 CNN-based models.

---
_Underlying data:_
avg of params_millions (%cnn%, n=12): 14.72M

_Confidence: high (0.90); tier T8_
```

_Judge score: 1.00. The system answer exactly matches the gold answer: 14.72M average across 12 CNN entries. Both the numeric value and the sample size are correct._

### Q38: What is the median citation count across the corpus?

**Gold answer.** 316

_Notes on how the gold was derived._ MEDIAN(papers.citation_count)

**System answer.**

```
The median citation count across the corpus is **316.0 citations**.

This figure is based on the full corpus of 100 documents, meaning that half of the works in the collection have been cited 316 times or fewer, and half have been cited 316 times or more. This relatively high median suggests the corpus is composed predominantly of well-established, influential works in their respective field.

---
_Underlying data:_
median citation count across corpus (n=100): 316.0

_Confidence: high (0.95); tier T8_
```

_Judge score: 1.00. The system answer exactly matches the gold answer of 316 citations, with no rounding error or hallucination._

### Q39: Is there a correlation between number of datasets used per paper and reported peak accuracy?

**Gold answer.** Pearson correlation typically near 0 — using more datasets doesn't strongly correlate with higher accuracy. Reported peak accuracies depend more on architecture and training tricks than dataset count.

_Notes on how the gold was derived._ Pearson(n_datasets_per_paper, max_accuracy_per_paper)

**System answer.**

```
There is essentially no correlation between the number of datasets used per paper and reported peak accuracy.

The Pearson correlation coefficient is **r = 0.040** (n = 64), which is negligibly close to zero, indicating virtually no linear relationship between dataset count and mean accuracy. This means that papers using more datasets do not tend to report higher (or lower) peak accuracy than papers using fewer datasets. The number of datasets a study employs appears to be driven by factors such as benchmarking breadth or domain coverage, rather than being a strategy that meaningfully influences reported performance outcomes.

---
_Underlying data:_
Pearson correlation between dataset count and mean accuracy: 0.040 (n=64)

_Confidence: high (0.85); tier T8_
```

_Judge score: 0.90. The system answer correctly identifies near-zero correlation and provides a specific Pearson r = 0.040, which aligns well with the gold answer's description of 'typically near 0.' The explanation abou_

### Q40: What is the maximum reported parameter count of any model in the corpus?

**Gold answer.** 100M parameters (reported by 'Going deeper in facial expression recognition using deep neu')

_Notes on how the gold was derived._ MAX(architectures.params_millions)

**System answer.**

```
The maximum reported parameter count of any model in the corpus is **100 million parameters (100M)**, based on the 26 models for which parameter counts are available.

---
_Underlying data:_
max of params_millions (all, n=26): 100.00M

_Confidence: high (0.90); tier T8_
```

_Judge score: 1.00. The system answer correctly identifies 100M parameters as the maximum, matching the gold answer exactly. The paper attribution is not mentioned in the system answer but the numeric value is fully corr_
