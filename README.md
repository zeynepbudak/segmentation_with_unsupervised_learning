# Customer Segmentation with Unsupervised Learning

Grouping the customers of an omnichannel shoe retailer (FLO) into segments with **K-Means** and **hierarchical clustering**, and describing each segment.

## Business problem

FLO wants to group its customers by their shopping behaviour, without predefined labels, so that each segment can get its own marketing strategy.

## Data

About 20,000 customers who made their last purchase in 2020–2021 and shopped both online and offline.

| Column | Description |
|---|---|
| `master_id` | Unique customer ID |
| `order_channel` | Channel used for shopping (Android, iOS, Desktop, Mobile, Offline) |
| `last_order_channel` | Channel of the most recent purchase |
| `first_order_date` / `last_order_date` | Dates of the first and the most recent purchase |
| `last_order_date_online` / `last_order_date_offline` | Most recent online / offline purchase date |
| `order_num_total_ever_online` / `_offline` | Total number of online / offline purchases |
| `customer_value_total_ever_online` / `_offline` | Total online / offline spend |
| `interested_in_categories_12` | Categories bought in the last 12 months |
| `store_type` | Companies the customer bought from (A, B, C) |

> The dataset is private and is not included in this repository.

## Method

1. **Features:** online and offline purchase counts, online and offline spend, **recency** (days since the last purchase) and **tenure** (days between the first and the last purchase).
2. **Transformation:** all features are strongly right-skewed, so they are log-transformed and then scaled to the 0–1 range. Without scaling, spend (in hundreds) would dominate purchase counts (single digits) in the distance calculation.
3. **K-Means:** the number of clusters is chosen with the **elbow method** (within-cluster sum of squares) and the **silhouette score** (how well each customer fits its own cluster compared with the nearest other cluster).
4. **Hierarchical clustering** with Ward linkage. The number of clusters is chosen from the dendrogram.
5. **Segment profiles:** mean and median of each feature per segment, and a cross-table that shows how the two segmentations overlap.

## How to run

```bash
pip install -r requirements.txt
python customer_segmentation.py --data data/flo_data_20K.csv
python customer_segmentation.py --data data/flo_data_20K.csv --k-kmeans 6 --k-hierarchical 5
```

The script prints the elbow and silhouette scores and the segment profiles. It saves the segment of each customer and the figures (`choosing_k.png`, `dendrogram.png`) in the `output/` folder. Hierarchical clustering on all 20,000 customers needs a few GB of memory.

## Tech stack

Python, pandas, scikit-learn, SciPy, matplotlib
