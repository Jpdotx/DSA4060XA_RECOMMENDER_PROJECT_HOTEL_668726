"""
Hotel Recommender - interactive prototype (DSA 4060XA, Project 24)

Run from the repository root:   streamlit run app/app.py

What it does
  * Existing reviewer : pick a (pseudonymised) reviewer from the dataset + a destination city
  * New traveller     : cold start - describe budget / amenities and optionally 1-3 hotels you liked
  * Returns Top-5..10 hotels in the chosen city with a short reason for each recommendation
  * Optional "variety" slider (MMR re-ranking) and price / amenity filters
All models come from src/recommender.py (the same code as in the notebooks).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import recommender as R  # noqa: E402

st.set_page_config(page_title="Hotel Recommender", page_icon="🏨", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1180px;}
      .tag {display:inline-block; padding:2px 9px; margin:0 6px 4px 0; border-radius:12px;
            background:#e8eef4; color:#1f3a56; font-size:0.78rem;}
      .tier-Budget {background:#e3f1e6;color:#1d5a2c;} .tier-Mid-range {background:#e8eef4;color:#1f3a56;}
      .tier-Upscale {background:#f3e9f7;color:#5a2a73;} .tier-Luxury {background:#fbeccc;color:#7a4a00;}
      .why {color:#444; font-size:0.92rem; margin:2px 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ data + models (cached)
@st.cache_resource(show_spinner="Loading data and fitting the models (about 10 seconds)...")
def load_everything():
    params = json.loads((ROOT / "outputs" / "best_params.json").read_text())
    inter, hotels, ix, X, fn = R.load_cleaned(str(ROOT / "data" / "cleaned"), name_weight=params["name_weight"])
    models = R.build_models(inter, ix, X, params)          # production fit: all available interactions
    hyb = R.HybridRecommender(models["Popularity"], models["Content"], models["ItemKNN"], models["SVD"],
                              cold_prior=True, **params["hybrid"]).fit(inter, ix)
    hotels_ix = hotels.set_index("hotel_id").loc[ix.items].reset_index()
    return params, inter, hotels_ix, ix, X, fn, models, hyb


params, inter, H, ix, X, fn, models, hyb = load_everything()
W = hyb.w
CITIES = sorted(H["city"].unique())
TIERS = ["Budget", "Mid-range", "Upscale", "Luxury"]
AMS = {k: v for k, v in R.AMENITY_LABEL.items() if k != "wifi"}


# ------------------------------------------------------------------ helpers
def candidate_mask(city, tiers, amenities, exclude_idx):
    m = (H["city"] == city).to_numpy() & H["tier"].isin(tiers).to_numpy()
    for a in amenities:
        m &= H[f"am_{a}"].to_numpy() == 1
    if len(exclude_idx):
        m[list(exclude_idx)] = False
    return m


def blend_for(model_name, comps, n_liked):
    """Final score of the chosen model from the z-scored components."""
    if model_name == "Hybrid (recommended)":
        return hyb.blend(comps, n_liked), W
    one = {"Popularity": "pop", "Content-based": "con", "Item-kNN CF": "knn", "SVD (latent factors)": "svd"}[model_name]
    w = {k: (1.0 if k == one else 0.0) for k in ("pop", "con", "knn", "svd")}
    return comps[one], w


def pref_components(tier_pref, amenities, mask):
    """Cold start without history: popularity + content built from the stated preferences."""
    z = R.HybridRecommender._z
    prof = R.preference_profile(fn, tier_pref, amenities)
    return dict(pop=z(models["Popularity"].pop, mask), con=z(models["Content"].score_from_profile(prof), mask),
                knn=np.zeros(ix.n_items), svd=np.zeros(ix.n_items))


def render_card(rank, j, reasons):
    h = H.iloc[j]
    am = [R.AMENITY_LABEL[c] for c in R.AMENITY_MAP if h.get(f"am_{c}", 0) == 1]
    with st.container(border=True):
        c1, c2 = st.columns([5, 2])
        with c1:
            st.markdown(f"**{rank}. {h['name']}**  ·  {h['city']}")
            chips = f"<span class='tag tier-{h['tier']}'>{h['tier']}</span>" + "".join(f"<span class='tag'>{a}</span>" for a in am[:5])
            st.markdown(chips, unsafe_allow_html=True)
            for r in reasons[:2]:
                st.markdown(f"<div class='why'>↳ {r}</div>", unsafe_allow_html=True)
        with c2:
            price = f"${h['price_usd']:.0f} / night" if pd.notna(h["price_usd"]) else "price n/a"
            rating = f"{h['ta_rating']:.1f} ★ TripAdvisor" if pd.notna(h["ta_rating"]) else ""
            st.markdown(f"**{price}**<br>{rating}", unsafe_allow_html=True)
            st.markdown(f"[Open on TripAdvisor]({h['url']})")


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🏨 Hotel Recommender")
mode = st.sidebar.radio("Who are we recommending for?", ["Existing reviewer (demo)", "New traveller (cold start)"])
city = st.sidebar.selectbox("Destination city", CITIES, index=CITIES.index("London") if "London" in CITIES else 0)
k = st.sidebar.slider("Number of recommendations", 5, 10, 5)
model_name = st.sidebar.selectbox("Recommendation model",
                                  ["Hybrid (recommended)", "Popularity", "Content-based", "Item-kNN CF", "SVD (latent factors)"])
variety = st.sidebar.slider("Variety (diversity re-ranking)", 0.0, 1.0, 0.0, 0.1,
                            help="0 = pure relevance. Higher values use Maximal Marginal Relevance to avoid near-identical hotels.")
tiers_sel = st.sidebar.multiselect("Price tiers (relative to the city)", TIERS, default=TIERS)
am_sel = st.sidebar.multiselect("Must-have amenities", list(AMS), format_func=lambda a: AMS[a])

hist_items, hist_ratings, exclude = [], [], set()
tier_pref, user_label = None, None

if mode.startswith("Existing"):
    cnt = inter.groupby("user_id").size()
    demo_users = sorted(cnt[cnt >= 3].index)[:400]
    uid = st.sidebar.selectbox("Reviewer (pseudonymised id)", demo_users)
    uh = inter[inter["user_id"] == uid].sort_values("date")
    hist_items = uh["hotel_id"].map(ix.i2i).to_numpy()
    hist_ratings = uh["rating"].to_numpy()
    exclude = set(hist_items.tolist())
    user_label = uid
else:
    tier_pref = st.sidebar.selectbox("Usual budget", TIERS, index=1)
    names = [f"{n} ({c})" for n, c in zip(H["name"], H["city"])]
    liked = st.sidebar.multiselect("Hotels you liked before (optional, up to 3)", names, max_selections=3)
    if liked:
        hist_items = np.array([names.index(x) for x in liked])
        hist_ratings = np.full(len(liked), 5)
        exclude = set(hist_items.tolist())
    user_label = "new traveller"

# ------------------------------------------------------------------ recommendation
st.title("Where to stay? Personalised hotel recommendations")
st.caption("Data: TripAdvisor hotel reviews for 15 European cities (coursework dataset). "
           "Reviewer ids are pseudonymised hashes. This is a prototype for DSA 4060XA, not a booking service.")

mask = candidate_mask(city, tiers_sel or TIERS, am_sel, exclude)
if mask.sum() == 0:
    st.warning("No hotels match these filters - relax the price tier or amenity selection.")
    st.stop()

if len(hist_items):
    comps, n_liked = R.fold_in_components(models, ix, hist_items, hist_ratings, mask)
else:
    comps, n_liked = pref_components(tier_pref, am_sel, mask), 0.0

score, wts = blend_for(model_name, comps, n_liked)
g = n_liked / (n_liked + hyb.tau) if hyb.tau > 0 else 1.0
s = np.where(mask, score, -np.inf)
pool = np.argsort(-s, kind="stable")[: max(50, k)]
pool = [j for j in pool if mask[j]]
top = R.mmr_rerank(score, pool, X, k, lam=1.0 - variety) if variety > 0 else pool[:k]

left, right = st.columns([3, 1])
with left:
    if mode.startswith("Existing"):
        st.subheader(f"Top {k} for {user_label} in {city}")
    else:
        st.subheader(f"Top {k} in {city} for a new traveller" + (" with 1–3 liked hotels" if len(hist_items) else " (cold start)"))
with right:
    st.metric("Hotels considered", int(mask.sum()))

tab_rec, tab_hist, tab_cmp, tab_about = st.tabs(["Recommendations", "Traveller history", "Compare with popularity", "About & responsible use"])

with tab_rec:
    rows = []
    for rank, j in enumerate(top, 1):
        reasons = R.explain_item(j, comps, wts, g, models["ItemKNN"], X, hist_items, hist_ratings, H, models["Popularity"].counts[j])
        if mode.startswith("New") and not len(hist_items):
            reasons = [f"Matches your stated preferences ({tier_pref.lower()} price level" + (", " + ", ".join(R.AMENITY_LABEL[a] for a in am_sel) if am_sel else "") + ")",
                       f"Frequently reviewed in {city} ({int(models['Popularity'].counts[j])} reviews in our data)"]
        render_card(rank, j, reasons)
        rows.append(dict(rank=rank, hotel=H.iloc[j]["name"], city=H.iloc[j]["city"], tier=H.iloc[j]["tier"], price_usd=H.iloc[j]["price_usd"], reason=" | ".join(reasons[:2])))
    st.download_button("Download this list (CSV)", pd.DataFrame(rows).to_csv(index=False), file_name="recommendations.csv", mime="text/csv")
    if len(hist_items) == 0 and mode.startswith("Existing"):
        st.info("This reviewer has no history in the data.")
    st.caption(f"History gate g = {g:.2f}: collaborative components get this share of their weight (n liked hotels = {int(n_liked)}). "
               "With no history the system relies on popularity and the stated preferences.")

with tab_hist:
    if len(hist_items):
        hh = H.iloc[hist_items][["name", "city", "tier"]].copy()
        hh["rating"] = hist_ratings
        st.dataframe(hh.rename(columns={"name": "hotel"}), hide_index=True, width="stretch")
    else:
        st.write("No hotel history - this is a cold-start request based only on the stated preferences.")

with tab_cmp:
    ps = np.where(mask, models["Popularity"].pop, -np.inf)
    ptop = [j for j in np.argsort(-ps, kind="stable")[:k] if mask[j]]
    a, b = st.columns(2)
    a.markdown("**Most popular hotels (same for everyone)**")
    a.table(pd.DataFrame({"hotel": H.iloc[ptop]["name"].values, "tier": H.iloc[ptop]["tier"].values, "reviews": models["Popularity"].counts[ptop].astype(int)}))
    b.markdown(f"**{model_name}**")
    b.table(pd.DataFrame({"hotel": H.iloc[top]["name"].values, "tier": H.iloc[top]["tier"].values, "reviews": models["Popularity"].counts[top].astype(int)}))
    st.caption(f"Overlap between the two lists: {len(set(ptop) & set(top))} of {k} hotels.")

with tab_about:
    res = ROOT / "outputs" / "results_summary.json"
    st.markdown("### How good is it? (held-out test set, destination protocol)")
    if res.exists():
        d = pd.DataFrame(json.loads(res.read_text())["dest"])[["model", "Recall@10", "NDCG@10", "MRR", "Coverage", "Novelty", "AvgPopPercentile"]]
        st.dataframe(d.round(3), hide_index=True, width="stretch")
    st.markdown(
        """
**What the evidence says.** The hybrid ranks the hotel a traveller really chose next about as well as the
popular-hotel baseline (differences are within statistical noise), but it is personalised, covers ~10× more of the
catalogue and recommends less obvious hotels. Reviewers in this data have only ~2.5 reviews each, so collaborative
signals are weak and the model leans on popularity and hotel attributes.

**Responsible use**
* **Privacy** – reviewer handles are replaced by salted hashes; review texts are not used or stored.
* **Popularity bias / fairness** – popularity-only lists give budget and little-known hotels almost no exposure;
  the *Variety* slider and the hybrid reduce this, but do not remove it.
* **Cold start** – new travellers get popularity + stated preferences; brand-new hotels are hard to surface for
  every model except the content-based one.
* **Filter bubbles** – content similarity can repeat the same hotel type; use the Variety slider.
* **Explanations** – each recommendation states the main reason, derived from the model component that contributed most.
* **Limits** – 15 cities (Paris is not in the review data), 2007–2019 stays, prices scraped for July 2019.
        """
    )
