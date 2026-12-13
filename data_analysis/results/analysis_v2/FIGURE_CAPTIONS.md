# Figure captions

## preprocess_shift_distributions.png

Each box describes same-image changes for a fixed split/class/arm; B=benign (blue), M=malignant (orange). Box=Q25–Q75; black line=median; whiskers=1.5 IQR; dots=all outside observations; n=finite pairs. Dashed line=no change. Original GT and unchanged compute_features definitions are used. Absolute changes use the feature's original normalized units. Within each feature row, splits share the same y-axis scale. Descriptive only; test is not used for parameter selection. Source: preprocess_feature_shift.csv.

## preprocess_relative_shift_distributions.png

Each box describes same-image changes for a fixed split/class/arm; B=benign (blue), M=malignant (orange). Box=Q25–Q75; black line=median; whiskers=1.5 IQR; dots=all outside observations; n=finite pairs. Dashed line=no change. Original GT and unchanged compute_features definitions are used. Percent=100*(processed-E0)/E0; zero baselines are missing. Contrast uses a symmetric-log y-axis, linear within +/-10%, so small baseline outliers remain visible without compressing the boxes. Within each feature row, splits share the same y-axis scale. Descriptive only; test is not used for parameter selection. Source: preprocess_feature_shift.csv.

## dataset_overview.png

Retained manifest composition, native-size distributions, GT foreground fractions, content-group sizes, and excluded classes. Histograms use 25 common equal-width bins, no image filtering. Groups represent image content matches, not verified patients. All excluded images belong to cross-class conflicts; raw files are retained. Sources: split_class_counts.csv, data_description.csv, duplicate_group_size_distribution.csv, excluded_images.csv.

## size_area_by_split_class.png

Native height, width and original GT area fraction by frozen split and class. B=benign, M=malignant. Boxes=Q25–Q75, line=median, whiskers=1.5 IQR, dots=outside observations, n=images. Source: data_description.csv.

## original_features_by_class.png

Original image feature distributions, overall and by split. Box=Q25–Q75, black line=median, whiskers=1.5 IQR; dots=outside values. n excludes only undefined feature values. MW=two-sided asymptotic Mann–Whitney U with tie correction and continuity correction; Holm adjusts three features within split. Image-level p-values are exploratory because content repeats remain. See content_group_median sensitivity rows in mann_whitney_features.csv. Sources: original_features.csv and mann_whitney_features.csv.

## original_feature_spearman.png

Pairwise original-feature scatterplots; color denotes class. Rho and p use finite pairs over all retained images. Tests are exploratory; overall correlations can reflect class/size confounding. CSV also reports each split/class, content-group median sensitivity, and Holm adjustment across three pairs. Sources: original_features.csv and spearman_feature_pairs.csv.

## representative_low_benign_298.png

Train-only low contrast representative: benign_298, benign; chosen nearest its train-tertile median, deterministic image_id tie-break, distinct content groups. Preprocessing is at native size; yellow contours use the same original GT coordinates. Fixed display limits [0,255], no auto contrast. E3 applies median before CLAHE. Source: representative_train_images.csv and representative_selection_rule.json; no model predictions.

## representative_medium_malignant_146.png

Train-only medium contrast representative: malignant_146, malignant; chosen nearest its train-tertile median, deterministic image_id tie-break, distinct content groups. Preprocessing is at native size; yellow contours use the same original GT coordinates. Fixed display limits [0,255], no auto contrast. E3 applies median before CLAHE. Source: representative_train_images.csv and representative_selection_rule.json; no model predictions.

## representative_high_malignant_185.png

Train-only high contrast representative: malignant_185, malignant; chosen nearest its train-tertile median, deterministic image_id tie-break, distinct content groups. Preprocessing is at native size; yellow contours use the same original GT coordinates. Fixed display limits [0,255], no auto contrast. E3 applies median before CLAHE. Source: representative_train_images.csv and representative_selection_rule.json; no model predictions.
