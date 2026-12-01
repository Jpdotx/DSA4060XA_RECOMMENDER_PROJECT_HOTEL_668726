"""
recommender.py  -  Hotel Recommender (DSA 4060XA, Individual Project, Option 24)
=================================================================================

One importable module that holds *all* project logic, so that the notebooks, the
Streamlit app and the report all use exactly the same code:

    1. Data preparation   load_raw -> build_hotels -> clean_interactions
    2. Item features      build_item_features   (price tier, stars, amenities, name tokens)
    3. Splitting          leave_last_out_split  (per-user, time ordered)
    4. Models             PopularityRecommender, ContentRecommender, ItemKNNRecommender,
                          SVDRecommender (PureSVD), HybridRecommender,
                          BiasMF (rating prediction), BiasBaseline
    5. Evaluation         Evaluator (Precision/Recall/NDCG/MRR@K, coverage, novelty,
                          diversity, popularity bias, Gini)  + bootstrap helpers
    6. Explanations       explain_item (human readable "why this hotel")

Terminology used throughout
---------------------------
user  = a TripAdvisor reviewer (pseudonymised)       item = a hotel
interaction = one review (rating 1-5) of a hotel by a user, with the month of the stay
"liked" = rating >= LIKE_THRESHOLD (4)                 destination = city of the stay
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

SEED = 42
LIKE_THRESHOLD = 4                      # rating >= 4  -> "liked" (relevant for ranking metrics)
HOTEL_ID_PATTERN = r"(g\d+-d\d+)"       # TripAdvisor geo id + hotel id inside every hotel url
PSEUDONYM_SALT = "dsa4060xa-project24"  # fixed salt: pseudonymisation (NOT anonymisation)

# local spellings / regions that appear inside hotel names but only encode *where* the hotel is
CITY_WORDS = ["firenze", "roma", "wien", "praha", "lisboa", "milano", "bruxelles", "brussel", "athina",
              "catalonia", "catalunya", "europe", "italia", "espana", "paris", "london", "rome", "vienna",
              "prague", "florence", "milan", "athens", "lisbon", "madrid", "berlin", "budapest",
              "barcelona", "amsterdam", "edinburgh", "brussels", "kensington", "bayswater", "paddington"]

# Amenities that actually occur in the scraped "hotel_features" column.
AMENITY_MAP = {
    "wifi": ["free wifi", "free internet"],
    "breakfast": ["breakfast included"],
    "restaurant": ["restaurant"],
    "pool": ["pool"],
    "bar": ["bar/lounge"],
    "room_service": ["room service"],
    "parking": ["free parking"],
    "fitness": ["fitness center"],
}


# ----------------------------------------------------------------------------------------
# 1. DATA PREPARATION
# ----------------------------------------------------------------------------------------
def pseudonymise(handle: str) -> str:
    """Replace a public TripAdvisor handle with a short salted hash (privacy by design)."""
    digest = hashlib.sha256((PSEUDONYM_SALT + str(handle)).encode("utf-8")).hexdigest()
    return "u_" + digest[:8]


def load_raw(raw_dir: str):
    """Read the two raw files: reviews (user, hotel_link, rating, date) and hotel metadata."""
    reviews = pd.read_csv(f"{raw_dir}/tripadvisor_hotel_review.csv")
    meta = pd.read_csv(f"{raw_dir}/tripadvisor_data.csv")
    return reviews, meta


def _parse_price(s) -> float:
    """'$1,228' -> 1228.0 ; missing -> NaN."""
    if pd.isna(s):
        return np.nan
    digits = re.sub(r"[^0-9.]", "", str(s))
    return float(digits) if digits else np.nan


def build_hotels(meta: pd.DataFrame) -> pd.DataFrame:
    """One clean row per hotel: id, name, city, country, price, TripAdvisor rating, amenities."""
    m = meta.copy()
    m["hotel_id"] = m["url"].str.extract(HOTEL_ID_PATTERN)[0]
    m = m.dropna(subset=["hotel_id"]).drop_duplicates("hotel_id")
    loc = m["locality"].str.split(",")
    m["city"] = loc.str[0].str.strip()
    m["country"] = loc.str[-1].str.strip()
    m["price_usd"] = m["price_per_night"].map(_parse_price)
    m["ta_rating"] = pd.to_numeric(m["tripadvisor_rating"], errors="coerce")
    m["amenities_raw"] = m["hotel_features"].fillna("").str.lower()
    for col, keys in AMENITY_MAP.items():
        m[f"am_{col}"] = m["amenities_raw"].map(lambda t, k=keys: int(any(x in t for x in k)))
    m = m.rename(columns={"hotel_name": "name"})
    keep = (["hotel_id", "name", "city", "country", "price_usd", "ta_rating", "url"]
            + [f"am_{c}" for c in AMENITY_MAP])
    return m[keep].reset_index(drop=True)


def _iterative_core(df: pd.DataFrame, min_user: int, min_item: int) -> pd.DataFrame:
    """Repeatedly drop users/hotels with too few interactions until the table is stable."""
    while True:
        u_ok = df.groupby("user_raw")["user_raw"].transform("size") >= min_user
        i_ok = df.groupby("hotel_id")["hotel_id"].transform("size") >= min_item
        new = df[u_ok & i_ok]
        if len(new) == len(df):
            return new
        df = new


def clean_interactions(reviews: pd.DataFrame, hotels: pd.DataFrame,
                       min_user: int = 2, min_item: int = 2):
    """
    Raw reviews -> cleaned interaction table + a step-by-step cleaning log.

    Steps (each is logged with the number of rows / users / hotels that remain):
      1 raw rows -> 2 extract hotel id -> 3 drop rows without a stay date -> 4 de-duplicate
      (user, hotel) keeping the most recent stay -> 5 keep hotels that have metadata ->
      6 iterative k-core (>= min_user reviews per user and >= min_item per hotel).
    """
    log = []

    def snap(step, d, why):
        log.append(dict(step=step, rows=len(d), users=d["user_raw"].nunique(),
                        hotels=d["hotel_id"].nunique(), note=why))

    d = reviews.rename(columns={"uid": "user_raw"}).copy()
    d["hotel_id"] = d["hotel_link"].str.extract(HOTEL_ID_PATTERN)[0]
    snap("1. raw reviews", d, "as scraped")
    d = d.dropna(subset=["hotel_id"])
    d["date"] = pd.to_datetime(d["date_of_stay"], format="%B %Y", errors="coerce")
    d = d.dropna(subset=["date"])
    snap("2. drop rows without stay date", d, "needed for time-ordered split")
    d = d.sort_values("date").drop_duplicates(["user_raw", "hotel_id"], keep="last")
    snap("3. de-duplicate user-hotel pairs", d, "keep the most recent stay")
    d = d[d["hotel_id"].isin(hotels["hotel_id"])]
    snap("4. keep hotels with metadata", d, "content features need metadata")
    d = _iterative_core(d, min_user, min_item)
    snap(f"5. {min_user}-core users / {min_item}-core hotels", d,
         "users need >=2 reviews to learn anything; hotels need >=2 to be linkable")

    d = d.merge(hotels[["hotel_id", "city"]], on="hotel_id")
    d["user_id"] = d["user_raw"].map(pseudonymise)
    out = (d[["user_id", "hotel_id", "rating", "date", "city"]]
           .sort_values(["user_id", "date", "hotel_id"]).reset_index(drop=True))
    out["rating"] = out["rating"].astype(int)
    return out, pd.DataFrame(log)


# ----------------------------------------------------------------------------------------
# 2. ITEM (HOTEL) FEATURES  -  used by the content-based model and by diversity metrics
# ----------------------------------------------------------------------------------------
def build_item_features(hotels: pd.DataFrame, name_weight: float = 0.6,
                        max_name_tokens: int = 80) -> sp.csr_matrix:
    """
    Numeric feature matrix X (n_hotels x d), rows L2-normalised so dot product = cosine.

    Blocks (city is deliberately NOT a feature, so taste can transfer between cities):
      * price tier   : percentile of the price *inside the hotel's own city* + z-score of log price
      * star level   : TripAdvisor rating rescaled to [0, 1]
      * amenities    : 8 binary flags (wifi, breakfast, restaurant, pool, bar, ...)
      * name tokens  : TF-IDF of the hotel name (captures chains/types: 'hostel', 'ibis', ...)
    """
    h = hotels.copy()
    city_med_price = h.groupby("city")["price_usd"].transform("median")
    price = h["price_usd"].fillna(city_med_price)
    h["price_pct"] = price.groupby(h["city"]).rank(pct=True)
    logp = np.log1p(price)
    h["price_z"] = (logp - logp.groupby(h["city"]).transform("mean")) / \
                   logp.groupby(h["city"]).transform("std").replace(0, 1)
    stars = h["ta_rating"].fillna(h.groupby("city")["ta_rating"].transform("median"))
    h["star01"] = ((stars - 3.0) / 2.0).clip(0, 1)

    dense_cols = ["price_pct", "price_z", "star01"] + [f"am_{c}" for c in AMENITY_MAP]
    dense = h[dense_cols].fillna(0.0).to_numpy(dtype=float)

    # city names (and local spellings) are removed so that "taste" can transfer between cities
    stop = set(ENGLISH_STOP_WORDS) | set(CITY_WORDS) | {"hotel", "hotels"}
    stop |= {w.lower() for c in h["city"].unique() for w in str(c).split()}
    tfidf = TfidfVectorizer(lowercase=True, token_pattern=r"[a-zA-Z]{3,}", min_df=8,
                            max_features=max_name_tokens, stop_words=sorted(stop))
    name_block = tfidf.fit_transform(h["name"].fillna(""))

    X = sp.hstack([sp.csr_matrix(dense), name_weight * name_block]).tocsr()
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A1
    norms[norms == 0] = 1.0
    X = sp.diags(1.0 / norms) @ X
    feature_names = dense_cols + [f"name:{t}" for t in tfidf.get_feature_names_out()]
    return X.tocsr(), feature_names


def price_tier_labels(hotels: pd.DataFrame) -> pd.Series:
    """Human-friendly price tier inside each city: Budget / Mid-range / Upscale / Luxury."""
    pct = hotels.groupby("city")["price_usd"].rank(pct=True)
    return pd.cut(pct, [0, .25, .6, .85, 1.0], labels=["Budget", "Mid-range", "Upscale", "Luxury"],
                  include_lowest=True).astype(object).fillna("Mid-range")


# ----------------------------------------------------------------------------------------
# 3. INDEXING AND SPLITTING
# ----------------------------------------------------------------------------------------
@dataclass
class Index:
    """Integer ids for users and hotels, plus per-hotel arrays that every model shares."""
    users: np.ndarray
    items: np.ndarray
    u2i: dict = field(repr=False)
    i2i: dict = field(repr=False)
    item_city: np.ndarray = field(repr=False)

    @classmethod
    def build(cls, inter: pd.DataFrame, hotels: pd.DataFrame):
        items = hotels.loc[hotels["hotel_id"].isin(inter["hotel_id"]), "hotel_id"].to_numpy()
        users = np.sort(inter["user_id"].unique())
        h = hotels.set_index("hotel_id").loc[items]
        return cls(users, items, {u: k for k, u in enumerate(users)},
                   {i: k for k, i in enumerate(items)}, h["city"].to_numpy())

    @property
    def n_users(self): return len(self.users)

    @property
    def n_items(self): return len(self.items)

    def encode(self, df: pd.DataFrame):
        return df["user_id"].map(self.u2i).to_numpy(), df["hotel_id"].map(self.i2i).to_numpy()


def leave_last_out_split(inter: pd.DataFrame, min_history: int = 3, seed: int = SEED):
    """
    Time-ordered leave-last-out split, per user.

        latest stay            -> 'test'
        second latest stay     -> 'val'   (used only to tune hyper-parameters)
        everything before      -> 'train'

    Users with fewer than `min_history` interactions keep everything in 'train' (their
    data still helps collaborative filtering, but they are not used for evaluation).
    Stays are only known to the month, so ties are broken with a seeded random number.
    """
    rng = np.random.default_rng(seed)
    d = inter.copy()
    d["_tie"] = rng.random(len(d))
    d = d.sort_values(["user_id", "date", "_tie"])
    d["_pos_from_end"] = d.groupby("user_id").cumcount(ascending=False)
    n = d.groupby("user_id")["user_id"].transform("size")
    d["split"] = "train"
    elig = n >= min_history
    d.loc[elig & (d["_pos_from_end"] == 1), "split"] = "val"
    d.loc[elig & (d["_pos_from_end"] == 0), "split"] = "test"
    return d.drop(columns=["_tie", "_pos_from_end"]).sort_index()


def to_csr(df: pd.DataFrame, ix: Index, value: str = "binary", min_rating: int | None = None):
    """Interaction table -> sparse user x hotel matrix (binary, or filled with the rating)."""
    if min_rating is not None:
        df = df[df["rating"] >= min_rating]
    u, i = ix.encode(df)
    vals = np.ones(len(df)) if value == "binary" else df["rating"].to_numpy(dtype=float)
    return sp.csr_matrix((vals, (u, i)), shape=(ix.n_users, ix.n_items))


# ----------------------------------------------------------------------------------------
# 4. MODELS
# ----------------------------------------------------------------------------------------
class BaseRecommender:
    """Common interface: fit(train_df, ix) then user_scores(u) -> score for every hotel."""
    name = "base"

    def fit(self, train: pd.DataFrame, ix: Index):
        raise NotImplementedError

    def user_scores(self, u: int) -> np.ndarray:
        raise NotImplementedError


class RandomRecommender(BaseRecommender):
    """Sanity lower bound: random scores."""
    name = "Random"

    def __init__(self, seed=SEED): self.seed = seed

    def fit(self, train, ix):
        self.ix = ix
        self.rng = np.random.default_rng(self.seed)
        return self

    def user_scores(self, u):
        return self.rng.random(self.ix.n_items)


class PopularityRecommender(BaseRecommender):
    """
    Baseline #1  'Most popular': score = number of training reviews of the hotel.
    mode='bayes' gives a quality-aware variant (IMDB-style weighted rating) for comparison.
    """
    def __init__(self, mode: str = "count", m: float = 5.0):
        self.mode, self.m = mode, m
        self.name = "Popularity" if mode == "count" else "Top-rated (Bayesian)"

    def fit(self, train, ix):
        u, i = ix.encode(train)
        cnt = np.bincount(i, minlength=ix.n_items).astype(float)
        if self.mode == "count":
            self.pop = cnt
        else:
            s = np.bincount(i, weights=train["rating"].to_numpy(float), minlength=ix.n_items)
            C = train["rating"].mean()
            self.pop = (s + self.m * C) / (cnt + self.m)   # shrink small-sample means to C
        self.counts = cnt
        return self

    def user_scores(self, u):
        return self.pop


class ContentRecommender(BaseRecommender):
    """
    Personalised model #1  Content-based filtering.

    User profile = rating-weighted mean of the feature vectors of the hotels the user
    reviewed, with weight (rating - 3): 5 stars pull the profile towards a hotel, 1 star
    pushes it away.  Score of a candidate hotel = cosine(profile, hotel features).
    """
    name = "Content-based"

    def __init__(self, X):
        self.X = X

    def fit(self, train, ix):
        self.ix = ix
        u, i = ix.encode(train)
        w = train["rating"].to_numpy(float) - 3.0
        W = sp.csr_matrix((w, (u, i)), shape=(ix.n_users, ix.n_items))
        absW = sp.csr_matrix((np.abs(w), (u, i)), shape=W.shape)
        Wu = W @ self.X                                   # sum_i w_ui x_i
        denom = np.asarray(absW.sum(axis=1)).ravel()
        # users whose ratings are all exactly 3: fall back to a plain mean (weight 1)
        plain = sp.csr_matrix((np.ones(len(u)), (u, i)), shape=W.shape) @ self.X
        zero = denom == 0
        P = sp.diags(1.0 / np.where(zero, 1, denom)) @ Wu
        P = P.tolil()
        for r in np.where(zero & (np.asarray(plain.sum(axis=1)).ravel() != 0))[0]:
            P[r] = plain[r]
        self.P = P.tocsr()
        self.has_history = np.asarray(np.bincount(u, minlength=ix.n_users)) > 0
        return self

    def profile(self, u):
        return self.P[u]

    def user_scores(self, u):
        if not self.has_history[u]:
            return np.zeros(self.ix.n_items)
        p = self.P[u]
        nrm = np.sqrt(p.multiply(p).sum())
        if nrm == 0:
            return np.zeros(self.ix.n_items)
        return np.asarray((self.X @ p.T).todense()).ravel() / nrm

    def score_from_profile(self, profile_vec):
        """Score hotels for a *new* traveller described only by a feature vector (cold start)."""
        nrm = np.sqrt(profile_vec.multiply(profile_vec).sum())
        if nrm == 0:
            return np.zeros(self.ix.n_items)
        return np.asarray((self.X @ profile_vec.T).todense()).ravel() / nrm


class ItemKNNRecommender(BaseRecommender):
    """
    Personalised model #2  Item-based neighbourhood collaborative filtering.

    Similarity of hotels i, j  =  co-likes(i, j) / ( sqrt(n_i n_j) + shrink )   (cosine on the
    binary 'liked' matrix, with a shrinkage term so that pairs seen together only once
    are not over-trusted).  Only the k most similar hotels per hotel are kept.
    Score of hotel j for user u = sum of sim(i, j) over hotels i the user liked.
    """
    name = "Item-kNN CF"

    def __init__(self, k: int = 50, shrink: float = 5.0, min_rating: int = LIKE_THRESHOLD):
        self.k, self.shrink, self.min_rating = k, shrink, min_rating

    def fit(self, train, ix):
        self.ix = ix
        B = to_csr(train, ix, "binary", self.min_rating)
        self.B = B
        n = np.asarray(B.sum(axis=0)).ravel()
        co = (B.T @ B).tocoo()
        mask = co.row != co.col
        r, c, v = co.row[mask], co.col[mask], co.data[mask]
        sim = v / (np.sqrt(n[r] * n[c]) + self.shrink)
        S = sp.csr_matrix((sim, (r, c)), shape=(ix.n_items, ix.n_items))
        # keep top-k neighbours per hotel
        rows, cols, vals = [], [], []
        for a in range(ix.n_items):
            s, e = S.indptr[a], S.indptr[a + 1]
            if e == s:
                continue
            d, idx = S.data[s:e], S.indices[s:e]
            if e - s > self.k:
                top = np.argpartition(-d, self.k)[: self.k]
                d, idx = d[top], idx[top]
            rows.extend([a] * len(d)); cols.extend(idx); vals.extend(d)
        self.S = sp.csr_matrix((vals, (rows, cols)), shape=S.shape)
        return self

    def user_scores(self, u):
        return np.asarray((self.B[u] @ self.S).todense()).ravel()

    def neighbours_of_user_liked(self, u, j):
        """Which liked hotels of user u contribute most to hotel j (used for explanations)."""
        liked = self.B[u].indices
        contrib = np.array([self.S[i, j] for i in liked])
        order = np.argsort(-contrib)
        return [(liked[o], contrib[o]) for o in order if contrib[o] > 0]


class SVDRecommender(BaseRecommender):
    """
    Advanced model #1  Latent-factor model (PureSVD, Cremonesi et al. 2010).

    Truncated SVD of the user x hotel 'liked' matrix:  R ~ U S V^T  with f latent factors.
    Hotel columns are damped by n_j^(-alpha) before the SVD to reduce popularity bias
    (alpha = 0 is plain PureSVD).  Score(u, j) = (U_u S) . (V_j).
    """
    name = "SVD (latent factors)"

    def __init__(self, n_factors: int = 32, alpha: float = 0.0, min_rating: int = LIKE_THRESHOLD,
                 seed: int = SEED):
        self.f, self.alpha, self.min_rating, self.seed = n_factors, alpha, min_rating, seed

    def fit(self, train, ix):
        self.ix = ix
        B = to_csr(train, ix, "binary", self.min_rating)
        n = np.asarray(B.sum(axis=0)).ravel()
        scale = np.where(n > 0, np.maximum(n, 1.0) ** (-self.alpha), 0.0)
        M = B @ sp.diags(scale)
        k = min(self.f, min(M.shape) - 1)
        U, s, Vt = svds(M.astype(float), k=k, random_state=self.seed)
        order = np.argsort(-s)
        self.US = U[:, order] * s[order]
        self.Vt = Vt[order]
        self.scale = scale
        self.B = B
        return self

    def user_scores(self, u):
        return (self.US[u] @ self.Vt)


class HybridRecommender(BaseRecommender):
    """
    Advanced model #2  History-adaptive weighted hybrid.

    For each user the component scores (popularity, content, item-kNN, SVD) are z-scored over
    the candidate hotels and blended:

        score = w_pop z(pop) + w_con z(content) + g(u) * ( w_knn z(kNN) + w_svd z(SVD) )
        g(u)  = n_u / (n_u + tau)     with n_u = number of *liked* hotels in the user's history

    Collaborative signals therefore fade in as history grows and fade out for new users, where
    the model falls back on content + popularity.  Weights and tau are tuned on validation data.
    """
    name = "Hybrid (adaptive)"

    def __init__(self, pop, con, knn, svd, w_pop=0.3, w_con=1.0, w_knn=1.0, w_svd=1.0, tau=1.0,
                 cold_prior=False):
        self.pop, self.con, self.knn, self.svd = pop, con, knn, svd
        # cold_prior=True: a hotel with NO reviews yet gets *neutral* popularity / kNN / SVD scores
        # (the candidate average) instead of the lowest ones - "unknown" is not "bad".  Only the
        # content signal then decides about brand-new hotels.
        self.cold_prior = cold_prior
        self.w = dict(pop=w_pop, con=w_con, knn=w_knn, svd=w_svd)
        self.tau = tau

    def fit(self, train, ix):
        self.ix = ix
        self.n_liked = np.bincount(ix.encode(train[train["rating"] >= LIKE_THRESHOLD])[0],
                                   minlength=ix.n_users).astype(float)
        return self

    def set_weights(self, **kw):
        for k, v in kw.items():
            if k == "tau":
                self.tau = v
            else:
                self.w[k.replace("w_", "")] = v
        return self

    @staticmethod
    def _z(s, mask):
        x = s[mask]
        sd = x.std()
        z = np.zeros_like(s, dtype=float)
        if sd > 0:
            z[mask] = (x - x.mean()) / sd
        return z

    def _z_cold(self, scores, mask):
        z = self._z(scores, mask)
        if self.cold_prior:
            z[(self.pop.counts == 0) & mask] = 0.0
        return z

    def components(self, u, mask):
        return dict(pop=self._z_cold(self.pop.user_scores(u), mask),
                    con=self._z(self.con.user_scores(u), mask),
                    knn=self._z_cold(self.knn.user_scores(u), mask),
                    svd=self._z_cold(self.svd.user_scores(u), mask))

    def blend(self, comps, n_liked):
        g = n_liked / (n_liked + self.tau) if self.tau > 0 else 1.0
        return (self.w["pop"] * comps["pop"] + self.w["con"] * comps["con"]
                + g * (self.w["knn"] * comps["knn"] + self.w["svd"] * comps["svd"]))

    def user_scores_masked(self, u, mask):
        return self.blend(self.components(u, mask), self.n_liked[u])

    def user_scores(self, u):
        return self.user_scores_masked(u, np.ones(self.ix.n_items, dtype=bool))


# ---- rating prediction models (MAE / RMSE) --------------------------------------------------
class GlobalMean:
    name = "Global mean"

    def fit(self, train, ix):
        self.mu = train["rating"].mean(); return self

    def predict(self, u, i):
        return np.full(len(u), self.mu)


class BiasBaseline:
    """Damped user + item bias model:  r_hat = mu + b_i + b_u  (Koren-style regularised means)."""
    name = "User+item bias"

    def __init__(self, lam_i=10.0, lam_u=10.0):
        self.lam_i, self.lam_u = lam_i, lam_u

    def fit(self, train, ix):
        u, i = ix.encode(train)
        r = train["rating"].to_numpy(float)
        self.mu = r.mean()
        ci = np.bincount(i, minlength=ix.n_items)
        self.bi = np.bincount(i, weights=r - self.mu, minlength=ix.n_items) / (self.lam_i + ci)
        resid = r - self.mu - self.bi[i]
        cu = np.bincount(u, minlength=ix.n_users)
        self.bu = np.bincount(u, weights=resid, minlength=ix.n_users) / (self.lam_u + cu)
        return self

    def predict(self, u, i):
        return np.clip(self.mu + self.bu[u] + self.bi[i], 1, 5)


class BiasMF:
    """
    Biased matrix factorisation (FunkSVD with biases), trained by stochastic gradient descent:
        r_hat = mu + b_u + b_i + p_u . q_i
    L2 regularisation `reg`; learning rate decays 5 % per epoch.
    """
    name = "Biased MF (SGD)"

    def __init__(self, n_factors=8, lr=0.01, reg=0.1, n_epochs=40, seed=SEED):
        self.f, self.lr, self.reg, self.epochs, self.seed = n_factors, lr, reg, n_epochs, seed

    def fit(self, train, ix):
        rng = np.random.default_rng(self.seed)
        u, i = ix.encode(train)
        r = train["rating"].to_numpy(float)
        self.mu = r.mean()
        self.bu = np.zeros(ix.n_users); self.bi = np.zeros(ix.n_items)
        self.P = 0.05 * rng.standard_normal((ix.n_users, self.f))
        self.Q = 0.05 * rng.standard_normal((ix.n_items, self.f))
        lr, reg = self.lr, self.reg
        n = len(r)
        for _ in range(self.epochs):
            for t in rng.permutation(n):
                a, b = u[t], i[t]
                pa, qb = self.P[a], self.Q[b]
                err = r[t] - (self.mu + self.bu[a] + self.bi[b] + pa @ qb)
                self.bu[a] += lr * (err - reg * self.bu[a])
                self.bi[b] += lr * (err - reg * self.bi[b])
                self.P[a] += lr * (err * qb - reg * pa)
                self.Q[b] += lr * (err * pa - reg * qb)
            lr *= 0.95
        return self

    def predict(self, u, i):
        return np.clip(self.mu + self.bu[u] + self.bi[i] + (self.P[u] * self.Q[i]).sum(axis=1), 1, 5)


def rating_metrics(model, df, ix):
    """MAE and RMSE of a rating model on the interactions in df."""
    u, i = ix.encode(df)
    pred = model.predict(u, i)
    err = pred - df["rating"].to_numpy(float)
    return dict(MAE=float(np.abs(err).mean()), RMSE=float(np.sqrt((err ** 2).mean())), n=len(df))


# ----------------------------------------------------------------------------------------
# 5. EVALUATION
# ----------------------------------------------------------------------------------------
def dcg_rank(rank: int, K: int) -> float:
    """NDCG@K for ONE relevant item at 1-based position `rank` (ideal DCG is 1)."""
    return 1.0 / np.log2(rank + 1) if rank <= K else 0.0


class Evaluator:
    """
    Leave-last-out evaluation.

    For every eligible user the held-out hotel (val or test) is the single *relevant* item,
    provided it was rated >= LIKE_THRESHOLD.  Candidates are all hotels the user has not
    already reviewed (in train, and in train+val when testing), restricted by `protocol`:

      'global'      : candidates = every hotel in the catalogue
      'destination' : candidates = hotels in the SAME CITY as the held-out hotel
                      (the traveller has told the system where they are going)

    Rank of the held-out hotel inside the candidate list gives the ranking metrics.
    With one relevant item:  Recall@K = HitRate@K,  Precision@K = Recall@K / K.
    Ties in the score are broken randomly (seeded), see _rank_and_list.
    """

    def __init__(self, split_df: pd.DataFrame, ix: Index, X, hotels: pd.DataFrame):
        self.df, self.ix, self.X = split_df, ix, X
        self.hotels = hotels.set_index("hotel_id").loc[ix.items]
        u, i = ix.encode(split_df)
        self.u, self.i = u, i
        self.seen = {}
        for stage, parts in (("val", ["train"]), ("test", ["train", "val"])):
            d = split_df[split_df["split"].isin(parts)]
            uu, ii = ix.encode(d)
            sets = {}
            for a, b in zip(uu, ii):
                sets.setdefault(a, set()).add(b)
            self.seen[stage] = sets
        self.target = {}
        for stage in ("val", "test"):
            d = split_df[split_df["split"] == stage]
            uu, ii = ix.encode(d)
            self.target[stage] = pd.DataFrame(dict(u=uu, i=ii, rating=d["rating"].to_numpy()))

    # -- model-independent helpers
    def eligible(self, stage):
        t = self.target[stage]
        return t[t["rating"] >= LIKE_THRESHOLD].reset_index(drop=True)

    def candidate_mask(self, stage, u, target_item, protocol):
        mask = np.ones(self.ix.n_items, dtype=bool)
        if protocol == "destination":
            mask &= self.ix.item_city == self.ix.item_city[target_item]
        seen = self.seen[stage].get(u, ())
        if len(seen):
            mask[list(seen)] = False
        return mask

    @staticmethod
    def _rank_and_list(scores, mask, target_item, K, rng):
        """
        1-based rank of the held-out hotel among the candidates, plus the top-K list.
        Equal scores are ordered by one shared random permutation (seeded), so a model that
        cannot separate hotels behaves like random ranking inside the tie - neither rewarded
        nor punished - and the ranks and the top-K lists are fully consistent.
        """
        s = np.where(mask, scores, -np.inf)
        noise = rng.random(len(s))
        t, nt = s[target_item], noise[target_item]
        rank = 1 + int((s > t).sum()) + int(((s == t) & (noise < nt)).sum())
        top = np.lexsort((noise, -s))[:K]
        top = top[mask[top]]
        return rank, top

    @staticmethod
    def rank_only(scores, mask, target_item, rng):
        """Same rank as _rank_and_list but without building the list (fast, used for tuning)."""
        s = np.where(mask, scores, -np.inf)
        noise = rng.random(len(s))
        t, nt = s[target_item], noise[target_item]
        return 1 + int((s > t).sum()) + int(((s == t) & (noise < nt)).sum())

    def evaluate(self, model, stage="test", protocol="destination", K=10, pre_mask=False,
                 seed=SEED):
        """Return (metrics dict, per-user DataFrame, list of top-K lists)."""
        rng = np.random.default_rng(seed)
        tg = self.eligible(stage)
        rows, lists = [], []
        for u, t in zip(tg["u"], tg["i"]):
            mask = self.candidate_mask(stage, u, t, protocol)
            if pre_mask and hasattr(model, "user_scores_masked"):
                sc = model.user_scores_masked(u, mask)
            else:
                sc = model.user_scores(u)
            rank, top = self._rank_and_list(sc, mask, t, K, rng)
            rows.append((u, t, rank, int(mask.sum())))
            lists.append(top)
        per = pd.DataFrame(rows, columns=["u", "target", "rank", "n_cand"])
        return self.summarise(per, lists, K), per, lists

    # -- aggregate metrics
    def summarise(self, per, lists, K):
        out = {}
        for k in sorted({5, K}):
            hit = (per["rank"] <= k).astype(float)
            out[f"Precision@{k}"] = float(hit.mean() / k)
            out[f"Recall@{k}"] = float(hit.mean())
            out[f"NDCG@{k}"] = float(np.mean([dcg_rank(r, k) for r in per["rank"]]))
        out["MRR"] = float((1.0 / per["rank"]).mean())
        out.update(self.beyond_accuracy(lists, K))
        out["n_users"] = len(per)
        return out

    def beyond_accuracy(self, lists, K):
        ix = self.ix
        flat = np.concatenate([l for l in lists if len(l)]) if len(lists) else np.array([], int)
        cover = len(np.unique(flat)) / ix.n_items
        # exposure Gini: how unequally the recommendation slots are spread over hotels
        cnt = np.bincount(flat, minlength=ix.n_items).astype(float)
        srt = np.sort(cnt)
        n = len(srt)
        gini = (2 * np.sum((np.arange(1, n + 1)) * srt) / (n * srt.sum()) - (n + 1) / n) if srt.sum() else 0
        # novelty = mean self-information  -log2 p(item)   (rarer hotels -> larger)
        p = (self.pop_train + 1.0) / (self.pop_train.sum() + ix.n_items)
        novelty = float(np.mean(-np.log2(p[flat]))) if len(flat) else 0.0
        # popularity bias: average popularity percentile of recommended hotels (0..1)
        pct = pd.Series(self.pop_train).rank(pct=True).to_numpy()
        arp = float(pct[flat].mean()) if len(flat) else 0.0
        share_top10 = float((pct[flat] >= 0.9).mean()) if len(flat) else 0.0
        # intra-list diversity = mean (1 - cosine) between recommended hotels (content space)
        ild = []
        for l in lists:
            if len(l) < 2:
                continue
            Z = self.X[l]
            sim = (Z @ Z.T).toarray()
            iu = np.triu_indices(len(l), 1)
            ild.append(1.0 - sim[iu].mean())
        return {"Coverage": float(cover), "Novelty": novelty, "Diversity(ILD)": float(np.mean(ild)),
                "AvgPopPercentile": arp, "ShareTop10%Pop": share_top10, "Gini": float(gini)}

    def set_popularity(self, train_df):
        u, i = self.ix.encode(train_df)
        self.pop_train = np.bincount(i, minlength=self.ix.n_items).astype(float)


def bootstrap_ci(values, n_boot=2000, seed=SEED, alpha=0.05):
    """Percentile bootstrap CI of the mean of per-user values."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a, b, n_boot=2000, seed=SEED):
    """Mean(a-b) with 95 % CI and the share of resamples where a > b (paired by user)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    return float(d.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975)), float((means > 0).mean())


def per_user_ndcg(per, K=10):
    return np.array([dcg_rank(r, K) for r in per["rank"]])



# ----------------------------------------------------------------------------------------
# 5b. PROJECT HELPERS  (data preparation to disk, loading, fast hybrid tuning)
# ----------------------------------------------------------------------------------------
def prepare_project(raw_dir: str, clean_dir: str, min_user: int = 2, min_item: int = 2):
    """Run the full cleaning pipeline and write data/cleaned/{interactions,hotels,cleaning_log}.csv."""
    reviews, meta = load_raw(raw_dir)
    hotels = build_hotels(meta)
    inter, log = clean_interactions(reviews, hotels, min_user, min_item)
    ix = Index.build(inter, hotels)
    hotels = hotels.set_index("hotel_id").loc[ix.items].reset_index()
    hotels["tier"] = price_tier_labels(hotels)
    split = leave_last_out_split(inter)
    split.to_csv(f"{clean_dir}/interactions.csv", index=False)
    hotels.to_csv(f"{clean_dir}/hotels.csv", index=False)
    log.to_csv(f"{clean_dir}/cleaning_log.csv", index=False)
    return split, hotels, log


def load_cleaned(clean_dir: str, name_weight: float = 0.6):
    """Load the cleaned tables and rebuild index + item feature matrix."""
    inter = pd.read_csv(f"{clean_dir}/interactions.csv", parse_dates=["date"])
    hotels = pd.read_csv(f"{clean_dir}/hotels.csv")
    ix = Index.build(inter, hotels)
    hotels = hotels.set_index("hotel_id").loc[ix.items].reset_index()
    X, feature_names = build_item_features(hotels, name_weight=name_weight)
    return inter, hotels, ix, X, feature_names


class HybridTuner:
    """
    Caches the z-scored component scores of every evaluation user once, so thousands of
    (weights, tau) combinations can be scored in a fraction of a second each.
    """
    def __init__(self, hybrid: HybridRecommender, ev: "Evaluator", stage="val",
                 protocol="destination"):
        self.h, self.cache = hybrid, []
        tg = ev.eligible(stage)
        for u, t in zip(tg["u"], tg["i"]):
            mask = ev.candidate_mask(stage, u, t, protocol)
            self.cache.append((u, t, mask, hybrid.components(u, mask), hybrid.n_liked[u]))

    def ranks(self, seed=SEED):
        """Rank of the held-out hotel for every cached user under the current weights."""
        rng = np.random.default_rng(seed)
        return np.array([Evaluator.rank_only(self.h.blend(c, n), m, t, rng)
                         for (u, t, m, c, n) in self.cache])

    def score(self, K=10, seed=SEED):
        ranks = self.ranks(seed)
        return dict(NDCG=float(np.mean([dcg_rank(r, K) for r in ranks])),
                    Recall=float((ranks <= K).mean()), MRR=float((1 / ranks).mean()))

    def grid(self, grids: dict, K=10):
        """Exhaustive search over a dict like {'w_pop': [...], 'w_con': [...], 'tau': [...]}."""
        import itertools
        keys = list(grids)
        out = []
        for vals in itertools.product(*[grids[k] for k in keys]):
            if all(v == 0 for k, v in zip(keys, vals) if k.startswith("w_")):
                continue
            self.h.set_weights(**dict(zip(keys, vals)))
            out.append({**dict(zip(keys, vals)), **self.score(K)})
        return pd.DataFrame(out).sort_values("NDCG", ascending=False).reset_index(drop=True)


DEFAULT_PARAMS = dict(
    name_weight=0.6,
    knn=dict(k=50, shrink=5.0, min_rating=LIKE_THRESHOLD),
    svd=dict(n_factors=32, alpha=0.0),
    hybrid=dict(w_pop=1.0, w_con=1.0, w_knn=0.5, w_svd=0.5, tau=2.0),
    mf=dict(n_factors=8, lr=0.01, reg=0.1, n_epochs=40),
    bias=dict(lam_i=10.0, lam_u=10.0),
)


def build_models(train: pd.DataFrame, ix: Index, X, params: dict | None = None):
    """Fit every ranking model on `train` and return them in a dict (hybrid reuses the parts)."""
    P = {**DEFAULT_PARAMS, **(params or {})}
    pop = PopularityRecommender().fit(train, ix)
    models = dict(
        Random=RandomRecommender().fit(train, ix),
        Popularity=pop,
        TopRated=PopularityRecommender("bayes").fit(train, ix),
        Content=ContentRecommender(X).fit(train, ix),
        ItemKNN=ItemKNNRecommender(**P["knn"]).fit(train, ix),
        SVD=SVDRecommender(**P["svd"]).fit(train, ix),
    )
    models["Hybrid"] = HybridRecommender(pop, models["Content"], models["ItemKNN"], models["SVD"],
                                         **P["hybrid"]).fit(train, ix)
    return models


def fold_in_components(models: dict, ix: Index, hist_items, hist_ratings, mask):
    """
    Score hotels for a traveller described only by a list of (hotel index, rating) pairs -
    no refitting needed.  Used by the prototype so that a *new* traveller can pick a few
    hotels they liked and immediately receive recommendations.  Returns z-scored components.
    """
    hist_items = np.asarray(hist_items, int)
    r = np.asarray(hist_ratings, float)
    con, knn, svd, pop = models["Content"], models["ItemKNN"], models["SVD"], models["Popularity"]
    z = HybridRecommender._z
    if len(hist_items) == 0:
        zero = np.zeros(ix.n_items)
        return dict(pop=z(pop.pop, mask), con=zero, knn=zero, svd=zero), 0.0
    w = r - 3.0
    Xh = con.X[hist_items]
    if np.abs(w).sum() > 0:
        prof = sp.csr_matrix(w[None, :]) @ Xh / np.abs(w).sum()
    else:
        prof = sp.csr_matrix(np.ones((1, len(w)))) @ Xh
    liked = hist_items[r >= LIKE_THRESHOLD]
    b = np.zeros(ix.n_items); b[liked] = 1.0
    knn_s = np.asarray((sp.csr_matrix(b) @ knn.S).todense()).ravel()
    m = b * svd.scale
    svd_s = (m @ svd.Vt.T) @ svd.Vt
    comps = dict(pop=z(pop.pop, mask), con=z(con.score_from_profile(prof), mask),
                 knn=z(knn_s, mask), svd=z(svd_s, mask))
    return comps, float(len(liked))


def preference_profile(feature_names, tier: str | None, amenities: list[str], stars: float = 0.7):
    """
    Cold-start 'user profile' built from stated preferences (no history): a sparse feature vector
    with the chosen price tier, a good star level and the wanted amenities switched on.
    """
    from scipy.stats import norm
    f = {n: k for k, n in enumerate(feature_names)}
    v = np.zeros(len(feature_names))
    mid = {"Budget": 0.12, "Mid-range": 0.42, "Upscale": 0.72, "Luxury": 0.92}
    if tier in mid:
        v[f["price_pct"]] = mid[tier]
        v[f["price_z"]] = float(norm.ppf(mid[tier]))
    v[f["star01"]] = stars
    for a in amenities:
        v[f[f"am_{a}"]] = 1.0
    return sp.csr_matrix(v[None, :])

# ----------------------------------------------------------------------------------------
# 6. EXPLANATIONS AND RE-RANKING  (used by the prototype)
# ----------------------------------------------------------------------------------------
AMENITY_LABEL = {"wifi": "free Wi-Fi", "breakfast": "breakfast included", "restaurant": "on-site restaurant",
                 "pool": "pool", "bar": "bar/lounge", "room_service": "room service",
                 "parking": "free parking", "fitness": "fitness centre"}


def mmr_rerank(scores, candidates, X, k, lam=0.7):
    """
    Maximal Marginal Relevance: pick items one by one maximising
        lam * relevance - (1 - lam) * max_similarity_to_already_picked.
    lam = 1 keeps the original ranking; smaller lam gives a more diverse list.
    """
    cand = list(candidates)
    s = np.asarray([scores[c] for c in cand], float)
    if s.std() > 0:
        s = (s - s.mean()) / s.std()
    chosen = []
    while cand and len(chosen) < k:
        if not chosen:
            best = int(np.argmax(s))
        else:
            sims = (X[cand] @ X[chosen].T).toarray().max(axis=1)
            best = int(np.argmax(lam * s - (1 - lam) * sims))
        chosen.append(cand[best]); cand.pop(best); s = np.delete(s, best)
    return chosen


def explain_item(j, comps, weights, g, knn_model, X, hist_items, hist_ratings, hotels_ix, pop_count):
    """
    Short human-readable reasons why hotel j was recommended (used in the prototype and report).

    comps      : z-scored component scores (pop, con, knn, svd) of the candidate hotels for this user
    weights    : hybrid weights dict;  g = history gate n_u / (n_u + tau)
    hist_items : indices of the hotels in the user's history, hist_ratings their ratings
    The components that contribute most to the final score are translated into sentences.
    """
    h = hotels_ix.iloc[j]
    contrib = {"pop": weights["pop"] * comps["pop"][j], "con": weights["con"] * comps["con"][j],
               "knn": g * weights["knn"] * comps["knn"][j], "svd": g * weights["svd"] * comps["svd"][j]}
    hist_items = np.asarray(hist_items, int)
    hist_ratings = np.asarray(hist_ratings, float)
    liked = hist_items[hist_ratings >= LIKE_THRESHOLD] if len(hist_items) else hist_items
    reasons = []
    if contrib["knn"] > 0.3 and len(liked):
        sims = np.array([knn_model.S[i, j] for i in liked])
        if sims.max() > 0:
            reasons.append(f"Travellers who liked {hotels_ix.iloc[liked[sims.argmax()]]['name']} also reviewed this hotel")
    if contrib["svd"] > 0.3 and not reasons:
        reasons.append("Fits the taste pattern shared by travellers with a similar stay history")
    if contrib["con"] > 0.3 and len(liked):
        sims = np.asarray((X[liked] @ X[j].T).todense()).ravel()
        i = liked[int(sims.argmax())]
        feats = [f"a {h['tier'].lower()} price level"] if h.get("tier") else []
        am = [AMENITY_LABEL[c] for c in AMENITY_MAP if h.get(f"am_{c}", 0) == 1 and c != "wifi"][:2]
        feats += am
        reasons.append(f"Similar in style to {hotels_ix.iloc[i]['name']}, which you rated highly"
                       + (f"; this hotel offers {', '.join(feats)}" if feats else ""))
    if contrib["pop"] > 0.3 or not reasons:
        reasons.append(f"Frequently reviewed in {h['city']} ({int(pop_count)} reviews in our data)")
    return reasons
