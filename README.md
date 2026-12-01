# Hotel Recommender – DSA 4060XA Individual Recommender Systems Project (Option 24)

**Student:** Sundus Moheddin (ID 668726) · BSc Data Science and Analytics, USIU-Africa
**Project:** 24 – Hotel Recommender (inputs: destination, price, rating, amenities)

A destination-aware hotel recommender built on real TripAdvisor reviews. A traveller picks a city and gets a
Top-5 to Top-10 list of hotels they have not reviewed yet, each with a plain-language reason. The project compares
popularity, content-based, item-kNN, SVD and a history-adaptive hybrid model, and evaluates them with accuracy,
beyond-accuracy and rating-prediction metrics.


## Repository structure
```
README.md               this file
PROJECT_REPORT.pdf      written report
requirements.txt
data/raw/               locally downloaded source files (not committed) + README
data/cleaned/           locally generated tables (not committed)
notebooks/              01 data understanding · 02 EDA · 03 baselines · 04 personalised models
                        05 advanced models · 06 evaluation, ablations and responsible-recommendation checks
src/recommender.py      all reusable code: cleaning, split, models, evaluator, explanations, MMR
app/app.py              Streamlit prototype
scripts/                download_data.py, prepare_data.py, run_all.py
outputs/                result tables (CSV/JSON) written by the notebooks
images/                 figures used in the notebooks and report
```

## How to run

Use Python 3.11 (tested). The data files are not included in this repository.

```bash
python -m pip install -r requirements.txt
```

The source is a TripAdvisor scrape and does not provide a redistribution license.
Do not upload the raw or cleaned data unless you have permission. If you have permission
to use the source files, download them and build the local cleaned tables:

```bash
python scripts/download_data.py
python scripts/prepare_data.py
python -m streamlit run app/app.py
```

If you already have permission-cleared source files, place `tripadvisor_hotel_review.csv`
and `tripadvisor_data.csv` in `data/raw/` instead of downloading them. The app expects the
generated files in `data/cleaned/`. To reproduce the notebook analysis after preparing the
data, run `python scripts/run_all.py`; it executes notebooks 01-06 and updates their outputs.

## Data
* **Source:** [thomsu/TripAdvisor_Recommender](https://github.com/thomsu/TripAdvisor_Recommender) – a scrape of TripAdvisor.com
  for European cities (hotel listings for a July 2019 stay window plus their reviews). The source does not provide a
  redistribution license; raw and cleaned data files are excluded from this repository.
* **Cleaning:** 57,706 raw reviews → drop missing dates → de-duplicate user-hotel pairs →
  keep hotels with metadata → 2-core filter → **25,319 interactions, 9,971 users, 4,429 hotels, 15 cities** (the source also lists Paris, with hotel
  metadata but no reviews). Average 2.5 reviews per user.
* **Privacy:** reviewer handles are replaced by salted SHA-256 hashes; review text is dropped; no demographic data is used.
* **Content features:** price tier and price percentile within the city, star level, eight amenity flags, TF-IDF of the hotel name.

## Method in brief
* **Split:** per-user, time-ordered leave-last-out (test = latest stay, validation = second latest, rest = training); only users
  with at least 3 reviews are evaluated. A hotel is *relevant* if the held-out rating is ≥ 4.
* **Protocol:** *destination* (primary) – candidates are the unseen hotels in the city of the held-out stay; *global* is also reported.
* **Models:** Random, Popularity, Bayesian top-rated, content-based, item-kNN, SVD (PureSVD), biased matrix factorisation
  (rating prediction), and a hybrid whose collaborative part is gated by the amount of user history.
* **Tuning:** on validation data only; the test set was evaluated once.
* **Prototype extras:** MMR "variety" re-ranking, price/amenity filters, cold-start mode, explanations per hotel.

## Main results (test set, 2,404 users, destination protocol, K = 10)
| Model | Recall@10 | NDCG@10 | MRR | Catalogue coverage | Avg popularity percentile |
|---|---|---|---|---|---|
| Random | 0.036 | 0.017 | 0.022 | 0.99 | 0.51 |
| Popularity | 0.098 | 0.047 | 0.045 | 0.04 | 0.98 |
| Content-based | 0.076 | 0.038 | 0.040 | 0.76 | 0.54 |
| Item-kNN | 0.055 | 0.029 | 0.032 | 0.98 | 0.56 |
| SVD | 0.065 | 0.032 | 0.035 | 0.32 | 0.79 |
| **Hybrid** | **0.098** | **0.051** | **0.052** | 0.43 | 0.89 |

Rating prediction (MAE / RMSE): global mean 0.801 / 1.023, user+item bias 0.740 / 0.958, biased MF 0.725 / 0.948.

**Honest reading:** the hybrid matches the popularity baseline on accuracy – the paired bootstrap difference is not
statistically significant (ΔNDCG@10 = +0.004, 95% CI −0.002 to +0.010) – and is significantly better than the content-only,
SVD and kNN models. Its advantage is beyond accuracy: about ten times the catalogue coverage of popularity, much more
personalised lists, and less concentrated exposure. With only ~2.5 reviews per user, collaborative filtering has little to learn from.
In a simulated new-hotel test, only the content-based model could surface hotels without reviews. Full tables, confidence intervals,
ablations and segment analyses are in `notebooks/06_evaluation.ipynb` and `outputs/`.

## Responsible recommendation (summary – details in the report)
Privacy (pseudonymisation), popularity bias and exposure fairness, user and item cold start, filter bubbles and diversity
(MMR slider), explanation honesty, and review manipulation / data bias.

## Limitations
Sparse data; scraped 2019 snapshot (prices are from one listing window); Paris has no reviews; month-level dates; one
held-out item per user; no information on the trip purpose or traveller type; offline metrics only (no user study).

## Acknowledgements and AI-assistance disclosure
Dataset: thomsu/TripAdvisor_Recommender (TripAdvisor content). Libraries: pandas, NumPy, SciPy, scikit-learn, Matplotlib, Streamlit, Jupyter.
This project was developed with the assistance of an AI coding assistant (Claude, Anthropic). 
