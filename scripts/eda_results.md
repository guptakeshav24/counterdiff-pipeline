# CompBench train split -- EDA

Source: `data_full/compbench_train.csv`
Total raw rows: **2905**

## 1. Raw row count per task (before any filtering)

| task                |   Count | Percentage   |
|:--------------------|--------:|:-------------|
| remove              |    1331 | 45.82%       |
| add                 |     982 | 33.80%       |
| replace             |     152 | 5.23%        |
| implicit_reasoning  |     100 | 3.44%        |
| action              |      89 | 3.06%        |
| location            |      73 | 2.51%        |
| multi_object_add    |      72 | 2.48%        |
| multi_object_remove |      72 | 2.48%        |
| view                |      34 | 1.17%        |


## 2. Mask and caption availability by task

| task                |   Count | Percentage   | Mask Present   | Caption Present   |
|:--------------------|--------:|:-------------|:---------------|:------------------|
| remove              |    1331 | 45.82%       | 100.00%        | 99.92%            |
| add                 |     982 | 33.80%       | 100.00%        | 99.80%            |
| replace             |     152 | 5.23%        | 100.00%        | 100.00%           |
| implicit_reasoning  |     100 | 3.44%        | 100.00%        | 100.00%           |
| action              |      89 | 3.06%        | 76.40%         | 0.00%             |
| location            |      73 | 2.51%        | 38.36%         | 0.00%             |
| multi_object_add    |      72 | 2.48%        | 100.00%        | 100.00%           |
| multi_object_remove |      72 | 2.48%        | 100.00%        | 100.00%           |
| view                |      34 | 1.17%        | 100.00%        | 0.00%             |


## 3. Task -> property mapping and filtering funnel

Rows on excluded tasks (implicit_reasoning, multi_object_add, multi_object_remove): 244
Rows with an unrecognized or missing task (dropped): 0
Rows after task filter (mapped to one of the 5 properties): 2661

Rows per property after task filter

| property    |   Count |
|:------------|--------:|
| existence   |    2313 |
| replacement |     152 |
| action      |      89 |
| location    |      73 |
| viewpoint   |      34 |
66 rows need a mask
view: 0 filled with full-frame masks
location/action: 0 filled via OWL-ViT+SAM, 66 could not be localized


## 4. Mask generation results

existence/replacement lose nothing here since they ship with native masks; action/location drop rows where OWL-ViT could not localize a subject from the instruction text (the loader drops any row still missing a mask after the backfill step).

Rows after mask filter: 2595

Final rows per property, after task filter and mask filter

| property    |   Count |
|:------------|--------:|
| existence   |    2313 |
| replacement |     152 |
| action      |      68 |
| viewpoint   |      34 |
| location    |      28 |


OWL-ViT+SAM detection failure rate for location/action

| task     |   rows |   mask present (detection succeeded) |   mask missing (detection failed) | failure rate   |
|:---------|-------:|-------------------------------------:|----------------------------------:|:---------------|
| location |     73 |                                   28 |                                45 | 61.6%          |
| action   |     89 |                                   68 |                                21 | 23.6%          |

Final filtered dataset (2595 rows) to `data_full/compbench_train_filtered.csv`



## 5. Instruction length (word count)

Excluding 1 row(s) with a missing `instruction` from this section.

| task     |   count |   mean |   median |   min |   max |
|:---------|--------:|-------:|---------:|------:|------:|
| action   |      68 |    8.5 |      8   |     5 |    18 |
| add      |     981 |   15.9 |     16   |     5 |    33 |
| location |      28 |    8.5 |      8.5 |     4 |    13 |
| remove   |    1331 |    5.7 |      6   |     3 |    15 |
| replace  |     152 |    9.1 |      8   |     6 |    16 |
| view     |      34 |   10.5 |     10   |     4 |    17 |
| overall  |    2594 |    9.9 |      8   |     3 |    33 |


## 6. Source-image reuse (rows sharing the same input_image)

Unique source images: 2595
Rows per source image: mean=1.00, median=1, max=1

|   rows sharing 1 source image |   number of such source images |
|------------------------------:|-------------------------------:|
|                             1 |                           2595 |


## 7. Sanity checks

- Duplicate `row_id` values: 0
- Rows with missing `instruction`: 1
- Rows with missing `task`: 0
