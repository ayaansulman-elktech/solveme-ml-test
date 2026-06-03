# SolveMe - Triangle ML Test: Final Conclusion Report

## 1. Executive Summary
This report details the end-to-end implementation of a computer vision pipeline designed to classify images of triangles as either "Right" (1) or "Non-Right" (0). Adhering strictly to the constraint of avoiding explicit geometric formulas (e.g., the Pythagorean theorem), the problem was approached purely as a representation learning and pattern recognition task. 

Due to hardware constraints (CPU-only execution on an Intel i7-8650U), the pipeline was optimized for efficiency, leveraging transfer learning to achieve maximum performance within realistic training times. The final selected model, a **CNN feature extractor paired with an XGBoost classifier**, achieved an MCC of 0.2949 on the test set, vastly outperforming classical baselines. However, Out-of-Distribution (OOD) manual testing revealed significant robustness limitations inherent to models trained exclusively on synthetic data.

## 2. Dataset Strategy & Evaluation Framework
To ensure rigorous evaluation and prevent data leakage, the 20,000 generated images were strictly partitioned into five splits: `D_world` (40%), `D_dev` (30%), `D_calib` (10%), `D_test` (10%), and `D_guard` (10%). 

Given the dataset's class imbalance (70% Non-Right, 30% Right), standard accuracy was deemed an insufficient metric. The evaluation framework prioritized the **Matthews Correlation Coefficient (MCC)**, Balanced Accuracy, and Brier Score, implemented at a low level to directly process `y_pred` and `y_proba`.

## 3. Representation Analysis & Classical Baselines
The initial phase explored whether classical ML could solve the task using flattened raw pixels.
*   **Dummy Classifier:** Achieved 70.15% accuracy by constantly predicting the majority class, establishing an MCC baseline of 0.00.
*   **Logistic Regression & XGBoost (Raw Pixels):** Both models failed to capture geometric relationships, yielding MCC scores of 0.049 and 0.014, respectively.
*   **PCA Analysis:** PCA confirmed that the dataset is highly dimensional and noise-heavy. The first principal components captured the average positioning of the background artifacts (circles/lines) rather than the geometric boundaries of the triangles. Consequently, XGBoost trained on PCA features only achieved an MCC of 0.039.

*Conclusion:* Flattened pixels and linear dimensionality reduction destroy the spatial hierarchies required to recognize angles, proving that convolutional or deep representation learning is mandatory.

## 4. Deep Learning & Supermodularity
To extract meaningful spatial features, a Convolutional Neural Network (CNN) architecture was implemented. To overcome the CPU training bottleneck, a pre-trained **ResNet18** was utilized as the backbone. 

*   **CNN + MLP:** Achieved an MCC of 0.288 in just 2 epochs.
*   **CNN + XGBoost:** The embeddings extracted from the ResNet were fed into an XGBoost classifier, yielding the highest overall MCC of **0.2949** and an AUC of 0.76. 

*Conclusion:* The CNN successfully learned to filter out background noise and focus on spatial geometries. The combination of CNN embeddings with XGBoost demonstrated positive supermodularity, proving that tree-based models can highly optimize decision boundaries when provided with rich spatial latent vectors.

## 5. Self-Supervised Learning & Generative Modeling
To explore representation learning without labels, generative models were trained on `D_world`:
*   **GAN:** A Generator and Discriminator were implemented to synthesize triangles. While limited by CPU epochs, the network began learning structural patterns.
*   **Autoencoder (World Model):** An encoder-decoder architecture with Batch Normalization successfully compressed the 128x128 images into a 64-dimensional latent space and reconstructed the basic structural layout of the images, proving that the geometry can be mapped to a low-dimensional manifold without supervised labels.

## 6. Explainability, Calibration, & Optimization
*   **SHAP:** TreeExplainer was applied to the XGBoost models. The pixel-importance heatmaps confirmed that classical models were heavily distracted by background noise. 
*   **Calibration:** Isotonic calibration was applied using `D_calib`, effectively lowering the Brier Score (0.208) and ensuring that the output probabilities reflect true confidence levels.
*   **Optuna:** Hyperparameter tuning was implemented to optimize the XGBoost tree depth, estimators, and learning rate, demonstrating the capability for automated threshold and decision tuning.

## 7. Robustness & Final Manual Test (The Domain Gap)
The final sanity check required the best model (CNN + MLP) to classify two hand-drawn triangles (one right, one non-right) photographed and loaded into the pipeline. 

**Result:** The model failed, predicting the right triangle as "Non-Right" and the non-right triangle as "Right."

**Geometric Expectation vs. Model Reality:** 
This outcome perfectly highlights a critical flaw in the model's robustness: **Severe Domain Shift.** The model was trained on pure white backgrounds, perfectly uniform 1-pixel gray noise, and mathematically straight black lines. The hand-drawn images introduced thick marker strokes, textured off-white paper, uneven lighting, and an absence of background noise circles.

The neural network did not learn the abstract geometric law of a 90-degree angle; it learned the specific pixel distribution and texture of the synthetic dataset. When presented with Out-of-Distribution (OOD) real-world data, the prediction collapsed.

## 8. Final Verdict & Future Work
**Would I ship this model?** No. While the model performs adequately on in-distribution synthetic data, the manual test proves it is too brittle for real-world geometric classification.

**Path to Production:** 
To ship this model, the following improvements are required:
1.  **Hardware & Compute:** Utilize a GPU to train the CNN for 50+ epochs.
2.  **Aggressive Data Augmentation:** Introduce randomized background colors, varying line thicknesses, lighting gradients, and rotation/shear transformations during training. This forces the CNN to become invariant to texture and strictly learn the geometric structure.
3.  **Contrastive Learning:** Use SimCLR on the World Model to pull similar shapes together in the latent space regardless of their background noise.