CLEVA SKIN PROTOTYPE DATASET (v1)

FILES
1. prototype_products_1000.csv
   1,000 selected face-skincare products with ingredient lists and match coverage.
2. prototype_product_profile_dataset.csv
   8,000 rows: each product paired with 8 example user profiles and a rule-generated label.
3. prototype_ml_train.csv
   Trainable rows only (caution vs suitable_under_available_evidence), grouped by product.
4. prototype_ml_test.csv
   Held-out test rows. No product in this file appears in the train file.
5. ingredient_suitability_matrix_used.csv
   The 1,475-row ingredient matrix used to generate features and labels.
6. prototype_dataset_report.json
   Counts, label rules, split details and limitations.

PROFILE SET
P01 Oily / Acne / Low sensitivity
P02 Oily / Blackheads / High sensitivity
P03 Dry / Dryness / Low sensitivity
P04 Dry / Redness / High sensitivity
P05 Combination / Acne / Medium sensitivity
P06 Sensitive / Redness / High sensitivity
P07 Normal / Texture / Low sensitivity
P08 Oily / Pores / Medium sensitivity

LABELS
- caution: a documented caution signal was found in matched ingredient records.
- suitable_under_available_evidence: >=65% ingredient coverage, at least one explicit profile-relevant positive ingredient flag, and no caution signal found.
- insufficient_evidence: evidence is insufficient. Kept in the full dataset but excluded from the binary ML train/test files.

IMPORTANT
These are prototype rule-generated labels, not clinical diagnoses or dermatologist-validated safety outcomes. Blank flags in the ingredient matrix mean unknown, not false. The model learns the rules used to generate labels. Do not describe its output as proof a product is safe.

PRODUCT SELECTION
1,000 face-skincare products, stratified across product categories. Selection requires at least 3 ingredient records and >=50% matched ingredient occurrences; higher coverage is prioritised.

TRAIN/TEST
80/20 product-group split. Profiles belonging to the same product are kept together to avoid product leakage.
