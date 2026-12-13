# Figure sources and uncertainty

All PDFs are 7-inch full double-column figures; fonts are embedded. Source CSVs are unrounded.

| Figure | Traceable CSV | Meaning |
| --- | --- | --- |
| main_results.pdf | main_results_source.csv | Primary selected runs; image means per seed, mean ± sample seed SD. |
| learning.pdf | learning_source.csv | Every selected arm/seed validation curve; retained epoch starred. |
| contrast.pdf | contrast_source.csv | Primary E1/E2/E3−E0 and labeled secondary/exploratory comparisons; 95% image bootstrap and paired-seed t CIs. |
| cases.pdf | cases_source.csv; cases_selection_status.csv | Exploratory largest positive gain/negative loss/nearest-zero seed-mean E3−E0; unavailable categories explicitly marked; distinct groups, image_id ties; fixed seed0 (or smallest declared seed), every seed Dice labeled; cyan truth/orange prediction. |
| image_shifts.pdf | image_shifts_source.csv | Exploratory native, letterbox and learned-grid descriptor relative shifts; median with Q25–Q75. Frozen definition, no refitting. |
