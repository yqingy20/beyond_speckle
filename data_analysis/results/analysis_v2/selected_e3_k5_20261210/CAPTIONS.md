# E3 k5 figure captions and speaking points

Common setting: 1920×1080, 16:9; 615 frozen images. E0 original, E1 median 3×3, E2 CLAHE clip 2/grid 8×8, E3* median 5×5 followed by the same CLAHE. All percentages are per-image changes relative to E0; dots = medians, lines = Q25–Q75, not confidence intervals. Axis ranges differ by metric; the legend lists each processing setting.

## 01_primary_feature_shifts_selected_e3.png

Speaking point: We keep the original three descriptor definitions and only align the E3 image analysis with the finally selected 5×5 setting.

Caption: Top row, median and IQR of the per-image relative change in lesion contrast, background texture SD and GT boundary gradient, 615 pairs each. Bottom row, the train medium example malignant_146 with fixed grayscale [0,255]; yellow is the unprocessed original GT contour, and no processed image changes geometry. Full values are in the primary rows of slide_plot_values.csv.

## 02_supplementary_shifts_selected_e3.png

Speaking point: These two supplementary ratios help separate texture amplification from relative boundary preservation; they do not indicate model performance.

Caption: Left, edge-to-texture ratio; right, background CV. Background regions are fixed from E0; 615 pairs, median/IQR. SUPPLEMENTARY / not pre-registered, an auxiliary interpretation that does not replace the primary descriptors. Full values are in the supplementary_not_preregistered rows of slide_plot_values.csv; formulas are in README.md.

## 03_train_low_selected_e3.png

Speaking point: The original train low-contrast example shown for E0–E3; the last column uses the 5×5 setting.

Caption: benign_298, benign, train; E0 contrast=0.730428. Images at native resolution, displayed with the original aspect ratio and fixed grayscale [0,255]; yellow is the original GT. Masks are unprocessed and the selection rule is unchanged: train E0 contrast is split into tertiles, and within each tertile the image closest to the tertile median is chosen (ties broken by image_id), with three distinct content groups. Full selection details: representative_train_images.csv (copied byte for byte from the original analysis folder).

## 04_train_medium_selected_e3.png

Speaking point: The original train medium-contrast example shown for E0–E3; the last column uses the 5×5 setting.

Caption: malignant_146, malignant, train; E0 contrast=1.153725. Images at native resolution, displayed with the original aspect ratio and fixed grayscale [0,255]; yellow is the original GT. Masks are unprocessed and the selection rule is unchanged: train E0 contrast is split into tertiles, and within each tertile the image closest to the tertile median is chosen (ties broken by image_id), with three distinct content groups. Full selection details: representative_train_images.csv (copied byte for byte from the original analysis folder).

## 05_train_high_selected_e3.png

Speaking point: The original train high-contrast example shown for E0–E3; the last column uses the 5×5 setting.

Caption: malignant_185, malignant, train; E0 contrast=2.032283. Images at native resolution, displayed with the original aspect ratio and fixed grayscale [0,255]; yellow is the original GT. Masks are unprocessed and the selection rule is unchanged: train E0 contrast is split into tertiles, and within each tertile the image closest to the tertile median is chosen (ties broken by image_id), with three distinct content groups. Full selection details: representative_train_images.csv (copied byte for byte from the original analysis folder).
