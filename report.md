# Strep Throat Classification Report

## High-Level Model Approach and Rationale

I began with a multimodal classifier that combined both image and clinical data. The initial baseline used an EfficientNet-B0 image backbone with a small neural branch for symptoms. It established a workable pipeline, but validation ROC-AUC remained in the low `0.60s`, and the training behavior showed clear overfitting as the training loss decreased while validation performance stalled.

My next focus was on reducing this overfitting. Previously, I was using transforms resized to `256x256` first and then cropped the images to `224x224` with random centers, along with Gaussian blur, translations, and random flips to introduce some variety. This also kept compute manageable on my laptop. However, using Grad-CAM, I saw a lot of highlighting toward the edge. That led me to believe that random crops were likely removing clinically relevant pixels. Hence, an important change was removing that cropping strategy and directly resizing to `224x224`. This made the image models more stable and kept the strongest multimodal baseline in the low `0.60s` ROC-AUC range in the final tuned notebook run.

I also tried different backbones for my neural network, but they did not create substantial improvement. At that point, I realized that instead of trying to find one perfect CNN, I should focus on building a better overall system. So I shifted to a setup where different base models produced their own outputs and a final model learned how to combine them.

In the second stage, I use an ExtraTrees model to combine the out-of-fold predictions of various base models with the raw symptom features and a simple symptom-count feature. I chose this setup because the dataset is small and no single model captures everything well: CNNs work better for the images, while tree-based models work better for the binary symptom data.

## How Images and Clinical Symptoms Are Used

For the images, I initially resized to `256x256` and then cropped everything to `224x224` because that is the standard input size for EfficientNet-B0, it matches the pretrained ImageNet setup, and it kept compute manageable on my laptop. The cropping also meant that I got more variety in the training pipeline. However, when I later looked at Grad-CAM, I noticed that the model was often highlighting the image edges, which made me think that the random crops might be discarding clinically relevant pixels. Because of that, I switched back to full-frame resizing so the model could consistently see the full throat view. On the clinical side, I used 7 yes/no symptom features. By themselves, these symptom variables were not very strong predictors, but they still carried useful information when I modeled them with tree-based methods such as RandomForest and ExtraTrees.

## Training and Validation Strategy

### Step 1: Base Model Training

- I used 5-fold `StratifiedGroupKFold` because the dataset only had 120 patients, and I did not want the final result to depend too much on one lucky or unlucky split.
- This meant I repeated the full train/validate process five times, each time training on four folds and validating on the remaining fold.
- I kept `patient_id` as the grouping variable even though every patient ID is unique in this dataset, because it is still good practice for medical data and would protect the pipeline if existing patients are repeated later.
- The stratified part kept the positive and negative cases more evenly balanced across folds.
- Before the 5-fold runs, I first did a randomized hyperparameter search for each model family and selected the best configuration by ROC-AUC on held-out folds.
- For the neural models, the search covered learning rate, weight decay, and dropout, and for the full-finetune run it also searched the classifier-head width. To keep this practical on my laptop, I used a smaller 3-fold search with shorter training and early stopping, and then retrained the selected configuration under the full 5-fold setup. With more compute, I would have done a more extensive search with more folds and longer training for each candidate.
- For the symptom-only tree models, I ran randomized search over `n_estimators`, `max_depth`, `min_samples_leaf`, and `max_features`, and again kept the setting with the best grouped cross-validated ROC-AUC.

#### The list of base models trained in Step 1 was:
- Frozen multimodal EfficientNet-B0: this was the main stable image-and-symptom baseline.
- Full-finetuned multimodal EfficientNet-B0: this used the same overall model, but with the backbone unfrozen so I could test whether changes to the backbone weights were beneficial.
- Image-only EfficientNet-B0: this was an ablation to measure what the image branch could do without any symptom input.
- Multimodal ResNet18: this was an alternate backbone to test whether a different CNN architecture added useful diversity.
- Symptom-only RandomForest: this modeled the small binary symptom set with a tree-based method that fit tabular data better than a deeper neural model by itself.
- Symptom-only ExtraTrees: this was a second symptom-only tree model that gave me another tabular signal and another point of comparison.

### Step 2: Base Model Evaluation

This step basically evaluates different models on their held-out fold predictions to see how they perform. Please refer to the notebook for plots.

### Step 3: Ensemble and Stacking

#### Weighted Image Ensemble

- Weighted image ensemble: this was the simplest combination method. I did not train a new model here. Instead, I took the frozen multimodal EfficientNet-B0, the full-finetuned multimodal EfficientNet-B0, the multimodal ResNet18, and the image-only EfficientNet-B0 and searched over candidate weight combinations to find the blend with the best OOF ROC-AUC.
- I used that weighted ensemble as an intermediate step because some of those models were weaker on their own, but they still made different mistakes, so I wanted to see whether they could add value when blended.
- In the final notebook, I sampled `500` candidate weight vectors from a Dirichlet distribution rather than choosing those weights manually.

#### Conservative Stack

- Conservative stack: Unlike the weighted ensemble, it did train a new combiner model. I built a new patient-level table where each row represented one patient and the columns contained the held-out predicted probabilities from the frozen multimodal EfficientNet-B0, the full-finetuned multimodal EfficientNet-B0, and the RandomForest symptom-only model.
- I also added the original symptom variables and a simple symptom-count feature so the final combiner could still use direct clinical information instead of relying only on model outputs.
- I then ran a randomized search over the ExtraTrees combiner settings, mainly `n_estimators`, `max_depth`, and `min_samples_leaf`, and kept the best setting before producing the final conservative stack predictions.
- The main difference between the weighted ensemble and the conservative stack is that the weighted ensemble uses a searched weighted average over image-side predictions only, while the conservative stack learns how to combine both model predictions and direct symptom information.

#### Aggressive Stack

- Aggressive stacked model: this was a broader version of the conservative stack.
- For the aggressive stack, I again trained an ExtraTrees combiner, but I expanded the input table to include the image-only EfficientNet-B0 predictions, the multimodal ResNet18 predictions, the symptom-only ExtraTrees predictions, and an additional upper-respiratory symptom count.
- I again used randomized search for the ExtraTrees combiner rather than fixing those settings by hand.
- The main difference between the conservative stack and the aggressive stack is that the conservative version uses a smaller set of the better performing models, while the aggressive version includes all baseline models.

## Evaluation Metrics and Key Results

I used ROC-AUC as the main metric because the main goal of this exercise was to measure how well the model separated positive and negative strep cases. I also tracked PR-AUC, accuracy, F1, sensitivity, specificity, and confusion matrices.

| Model | ROC-AUC | PR-AUC | Accuracy | F1 | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen multimodal EfficientNet-B0 baseline | `0.6339` | `0.6572` | `0.5667` | `0.4800` | `0.4000` | `0.7333` |
| Image-only EfficientNet-B0 | `0.5886` | `0.5970` | `0.5750` | `0.5565` | `0.5333` | `0.6167` |
| Full-finetuned multimodal EfficientNet-B0 | `0.6075` | `0.5874` | `0.5667` | `0.4091` | `0.3000` | `0.8333` |
| Multimodal ResNet18 | `0.5469` | `0.5779` | `0.5250` | `0.3596` | `0.2667` | `0.7833` |
| Symptom-only RandomForest | `0.6665` | `0.6743` | `0.6167` | `0.6290` | `0.6500` | `0.5833` |
| Symptom-only ExtraTrees | `0.6576` | `0.6926` | `0.6167` | `0.6167` | `0.6167` | `0.6167` |
| Weighted image ensemble | `0.6600` | `0.6893` | `0.5917` | `0.4731` | `0.3667` | `0.8167` |
| Conservative stacked model | `0.6942` | `0.7109` | `0.6000` | `0.5789` | `0.5500` | `0.6500` |
| Aggressive stacked model | `0.7182` | `0.7207` | `0.6167` | `0.5818` | `0.5333` | `0.7000` |

Refer to the notebook's Part II 2A through 2E for more detailed evaluation of the base models, and Part II 3A through 3D for more detailed evaluation of the combination models.

## Key Limitations, Risks, and Failure Modes

The main limitation is dataset size: 120 patients is extremely small for a vision task. Fold-to-fold variance is therefore high, and even strong cross-validated results should be interpreted cautiously. There is no independent external test set, so real-world generalization remains uncertain. The image models may rely on spurious cues such as lighting, framing, blur, or camera quality rather than pathology. The stacked models may also look stronger than they truly are unless evaluated with more data.

## Model Interpretability Approach

Interpretability is handled with Grad-CAM to see highlighted regions of the image contributing to the output.

## Recommended Next Steps

If I had more time, I would would try to explore more backbones, try different number of folds in SGKF. More time could also be spent on hyperparameter tuning. We can also spend more time trying to come up with groups like upper_respiratory_symptoms. I think the biggest win will actually  come from collecting more and more diverse data, and exploring stronger domain-relevant pretraining. We should also focus on improving throat region localization.
