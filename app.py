from pathlib import Path
from io import BytesIO
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Tasmania Airbnb Predictive App",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#FF2B70"
DARK = "#102D4D"

CLASSIFIER_PATH = Path("models/summer_availability_classifier.joblib")
REGRESSOR_PATH = Path("models/nightly_price_regressor.joblib")
METADATA_PATH = Path("models/model_metadata.json")

st.markdown(
    f"""
    <style>
    .stApp {{ background: #FFFFFF; }}
    [data-testid="stSidebar"] {{
        background: #F0F2F6;
        border-right: 1px solid #E5E7EB;
    }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top: 1.2rem; }}
    .block-container {{ padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1500px; }}
    h1, h2, h3 {{ color: #20232B; font-weight: 600; }}
    [data-testid="stMetricLabel"] {{ color: {ACCENT}; font-weight: 650; }}
    [data-testid="stExpander"] {{
        border: 0; border-bottom: 1px solid #E5E7EB; border-radius: 0;
    }}
    .stButton > button, .stDownloadButton > button {{
        background: {ACCENT}; color: white; border: 0; border-radius: 5px;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        background: #E91E63; color: white; border: 0;
    }}
    hr {{ border-color: #E5E7EB; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 2. DATA FILES AND SNAPSHOT LOADING
# ============================================================

def find_file(candidates):
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    return None


LISTINGS_PATH = find_file([
    "data/listings.csv.gz", "data/listings.csv",
    "listings.csv.gz", "listings.csv",
    "listings(1).csv.gz", "listings(1).csv",
])
CALENDAR_PATH = find_file([
    "data/calendar.csv.gz", "data/calendar.csv",
    "calendar.csv.gz", "calendar.csv", "calendar(1).csv.gz",
])


@st.cache_data(show_spinner="Loading Airbnb listings...")
def read_listings(path_or_name, file_bytes=None):
    if file_bytes is not None:
        df = pd.read_csv(BytesIO(file_bytes), compression="infer", low_memory=False)
    else:
        df = pd.read_csv(path_or_name, compression="infer", low_memory=False)
    if "id" not in df.columns:
        raise ValueError("The listings file must contain an 'id' column.")
    df["id"] = df["id"].astype("string")
    return df


@st.cache_data(show_spinner="Loading Airbnb calendar...")
def read_calendar(path_or_name, file_bytes=None):
    usecols = lambda c: c in {"listing_id", "date", "available"}
    if file_bytes is not None:
        df = pd.read_csv(
            BytesIO(file_bytes), compression="infer",
            usecols=usecols, low_memory=False
        )
    else:
        df = pd.read_csv(
            path_or_name, compression="infer",
            usecols=usecols, low_memory=False
        )

    required = {"listing_id", "date", "available"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            "Calendar file is missing: " + ", ".join(sorted(missing))
        )

    df["listing_id"] = df["listing_id"].astype("string")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    availability_map = {
        "t": True, "true": True, "1": True,
        "f": False, "false": False, "0": False,
    }
    df["available_bool"] = (
        df["available"].astype("string").str.strip().str.lower()
        .map(availability_map)
    )
    return df.dropna(subset=["listing_id", "date", "available_bool"]).copy()


def make_availability_labels(calendar_df):
    """
    Reproduce the pipeline's calendar target rule:
    exactly 90 observed summer dates and 275 observed non-summer dates;
    summer rate >= non-summer rate + 0.20.
    """
    df = calendar_df[["listing_id", "date", "available_bool"]].copy()
    df = df.dropna(subset=["listing_id", "date", "available_bool"])
    # Calendar target construction counts distinct listing/date observations.
    df = df.drop_duplicates(["listing_id", "date"])
    df["season"] = np.where(
        df["date"].dt.month.isin([12, 1, 2]), "summer", "non_summer"
    )

    summary = (
        df.groupby(["listing_id", "season"], observed=True)
        .agg(
            available_days=("available_bool", "sum"),
            observed_days=("date", "nunique"),
        )
        .reset_index()
        .pivot(index="listing_id", columns="season",
               values=["available_days", "observed_days"])
    )
    summary.columns = [
        f"{metric}_{season}" for metric, season in summary.columns
    ]
    summary = summary.reset_index()

    required = [
        "available_days_summer", "observed_days_summer",
        "available_days_non_summer", "observed_days_non_summer",
    ]
    for col in required:
        if col not in summary:
            summary[col] = np.nan

    summary["summer_rate"] = (
        summary["available_days_summer"] / summary["observed_days_summer"]
    )
    summary["non_summer_rate"] = (
        summary["available_days_non_summer"]
        / summary["observed_days_non_summer"]
    )

    full_coverage = (
        summary["observed_days_summer"].eq(90)
        & summary["observed_days_non_summer"].eq(275)
    )
    summary["summer_concentrated"] = np.where(
        full_coverage,
        (
            summary["summer_rate"]
            >= summary["non_summer_rate"] + 0.20
        ).astype("int8"),
        np.nan,
    )
    summary["availability_classification"] = summary[
        "summer_concentrated"
    ].map({
        1.0: "Summer-concentrated availability",
        0.0: "Not summer-concentrated",
    })
    return summary


# Datasets are loaded from the project data/ folder; uploads are disabled.

try:
    if LISTINGS_PATH is None or CALENDAR_PATH is None:
        st.error(
            "Could not find listings.csv(.gz) and calendar.csv(.gz). "
            "Place both files in the project's data/ folder."
        )
        st.stop()
    listings = read_listings(str(LISTINGS_PATH))
    calendar = read_calendar(str(CALENDAR_PATH))
    listings_source = str(LISTINGS_PATH)
    calendar_source = str(CALENDAR_PATH)
    snapshot_key = (
        f"{LISTINGS_PATH.stat().st_mtime_ns}-"
        f"{CALENDAR_PATH.stat().st_mtime_ns}"
    )

    if listings.empty or calendar.empty:
        st.error("The listings or calendar dataset is empty.")
        st.stop()

    availability = make_availability_labels(calendar)
    properties = listings.merge(
        availability, left_on="id", right_on="listing_id",
        how="left", validate="one_to_one"
    )
    properties.drop(columns=["listing_id"], inplace=True, errors="ignore")

except Exception as exc:
    st.error(f"Unable to load/process the datasets: {exc}")
    st.stop()

calendar_min = calendar["date"].min()
calendar_max = calendar["date"].max()
calendar_days = calendar["date"].nunique()
listing_count = listings["id"].nunique()

# ============================================================
# 3. PIPELINE ARTIFACT LOADING AND FEATURE PREPARATION
# ============================================================

@st.cache_resource
def load_research_models(classifier_path, regressor_path, metadata_path,
                         classifier_mtime, regressor_mtime, metadata_mtime):
    """Load the exact fitted pipelines exported by the Modeling notebook."""
    classifier = joblib.load(classifier_path)
    regressor = joblib.load(regressor_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return classifier, regressor, metadata


def get_pipeline_numeric_columns(pipeline):
    """Read numeric/categorical column assignments from fitted ColumnTransformer."""
    preprocessor = pipeline.named_steps["preprocessor"]
    numeric_cols, categorical_cols = [], []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "numeric":
            numeric_cols.extend(list(columns))
        elif name == "categorical":
            categorical_cols.extend(list(columns))
    return numeric_cols, categorical_cols


def clean_numeric(series):
    # Same currency cleanup used in DTPREP, including "$1,250.00".
    cleaned = (
        series.astype("string")
        .str.replace(r"[^0-9.\-]", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def prepare_listing_features(raw_df, feature_names, pipeline):
    """
    Reproduce the listing-level transformations from DTPREP, then align
    the result to the exact ordered feature names saved by Modeling.
    No calendar target/audit columns are used as model predictors.
    """
    frame = raw_df.copy()

    numeric_columns = [
        "hosts_time_as_user_years", "hosts_time_as_user_months",
        "hosts_time_as_host_years", "hosts_time_as_host_months",
        "host_listings_count", "host_total_listings_count",
        "accommodates", "bathrooms", "bedrooms", "beds",
        "minimum_nights", "maximum_nights", "minimum_minimum_nights",
        "maximum_minimum_nights", "minimum_maximum_nights",
        "maximum_maximum_nights", "minimum_nights_avg_ntm",
        "maximum_nights_avg_ntm", "number_of_reviews",
        "number_of_reviews_ltm", "number_of_reviews_l30d",
        "availability_30", "availability_60", "availability_90",
        "availability_365", "availability_eoy",
        "estimated_occupancy_l365d", "estimated_revenue_l365d",
        "review_scores_rating", "review_scores_accuracy",
        "review_scores_cleanliness", "review_scores_checkin",
        "review_scores_communication", "review_scores_location",
        "review_scores_value", "calculated_host_listings_count",
        "calculated_host_listings_count_entire_homes",
        "calculated_host_listings_count_private_rooms",
        "calculated_host_listings_count_shared_rooms",
        "reviews_per_month",
    ]
    for col in numeric_columns:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

    for col in ["host_response_rate", "host_acceptance_rate"]:
        if col in frame.columns:
            values = frame[col].astype("string").str.strip()
            has_percent = values.str.contains("%", na=False)
            parsed = pd.to_numeric(
                values.str.replace("%", "", regex=False), errors="coerce"
            )
            frame[col] = parsed.where(~has_percent, parsed / 100)
            frame[col] = frame[col].where(frame[col] <= 1, frame[col] / 100)

    for col in [
        "price", "price_quote_total_price", "price_quote_price_per_night"
    ]:
        if col in frame.columns:
            frame[col] = clean_numeric(frame[col])

    for col in [
        "host_is_superhost", "host_has_profile_pic",
        "host_identity_verified", "instant_bookable", "has_availability",
    ]:
        if col in frame.columns:
            values = frame[col].astype("string").str.strip().str.lower()
            frame[col] = values.map({
                "t": "yes", "f": "no", "true": "yes", "false": "no"
            }).astype("string")

    categorical_columns = [
        "host_response_time", "host_location", "host_neighbourhood",
        "neighbourhood", "neighbourhood_cleansed",
        "neighbourhood_group_cleansed", "property_type",
        "room_type", "bathrooms_text",
    ]
    for col in categorical_columns:
        if col in frame.columns:
            frame[col] = (
                frame[col].astype("string").str.strip().str.lower()
                .replace("", pd.NA)
            )

    for col in [
        "last_scraped", "host_since", "price_quote_checkin_date",
        "price_quote_checkout_date", "calendar_updated",
        "calendar_last_scraped", "first_review", "last_review",
    ]:
        if col in frame.columns:
            frame[col] = pd.to_datetime(frame[col], errors="coerce")

    if {"first_review", "last_scraped"}.issubset(frame.columns):
        frame["review_history_years"] = (
            (frame["last_scraped"] - frame["first_review"])
            .dt.days.div(365.25).clip(lower=0)
        )

    # Use the fitted pipeline's actual type assignments. This is critical:
    # e.g. DTPREP's price feature is numeric even if the source CSV stores "$150".
    numeric_model_cols, categorical_model_cols = (
        get_pipeline_numeric_columns(pipeline)
    )
    aligned = frame.reindex(columns=feature_names).copy()

    for col in numeric_model_cols:
        if col in aligned.columns:
            # Price and other numeric fields can arrive as formatted strings.
            if col == "price":
                aligned[col] = clean_numeric(aligned[col])
            else:
                aligned[col] = pd.to_numeric(aligned[col], errors="coerce")

    for col in categorical_model_cols:
        if col in aligned.columns:
            aligned[col] = (
                aligned[col].astype("object")
                .where(aligned[col].notna(), np.nan)
            )

    # Ensure feature order is exactly the same as the notebook's X matrix.
    return aligned.loc[:, feature_names]


def run_research_predictions(raw_df, classifier, regressor, metadata):
    cls_features = metadata["classification_features"]
    reg_features = metadata["regression_features"]

    X_cls = prepare_listing_features(raw_df, cls_features, classifier)
    X_reg = prepare_listing_features(raw_df, reg_features, regressor)

    threshold = float(metadata["classification_threshold"])
    probabilities = classifier.predict_proba(X_cls)
    classes = list(classifier.classes_)
    if 1 not in classes:
        raise ValueError("Saved classifier does not contain positive class 1.")
    summer_probability = probabilities[:, classes.index(1)]
    predicted_class = (summer_probability >= threshold).astype("int8")

    predicted_price = regressor.predict(X_reg)

    result = pd.DataFrame(index=raw_df.index)
    result["pipeline_summer_probability"] = summer_probability
    result["pipeline_summer_prediction"] = predicted_class
    result["pipeline_availability_classification"] = pd.Series(
        predicted_class, index=raw_df.index
    ).map({
        1: "Summer-concentrated availability",
        0: "Not summer-concentrated",
    })
    result["pipeline_predicted_price"] = predicted_price
    return result


def load_models_if_available():
    missing = [
        str(path) for path in
        [CLASSIFIER_PATH, REGRESSOR_PATH, METADATA_PATH]
        if not path.exists()
    ]
    if missing:
        return None, None, None, missing
    classifier, regressor, metadata = load_research_models(
        str(CLASSIFIER_PATH), str(REGRESSOR_PATH), str(METADATA_PATH),
        CLASSIFIER_PATH.stat().st_mtime_ns,
        REGRESSOR_PATH.stat().st_mtime_ns,
        METADATA_PATH.stat().st_mtime_ns,
    )
    return classifier, regressor, metadata, []


try:
    research_classifier, research_regressor, model_metadata, missing_models = (
        load_models_if_available()
    )
    if not missing_models:
        prediction_cache_key = (
            snapshot_key,
            CLASSIFIER_PATH.stat().st_mtime_ns,
            REGRESSOR_PATH.stat().st_mtime_ns,
            METADATA_PATH.stat().st_mtime_ns,
        )
        @st.cache_data(show_spinner="Running research models on the listings snapshot...")
        def cached_snapshot_predictions(cache_key, _raw_df, _classifier, _regressor, _metadata):
            # The explicit key changes whenever the uploaded snapshot or any
            # exported model artifact changes. Large data/model objects are
            # excluded from Streamlit's cache hashing.
            return run_research_predictions(
                _raw_df, _classifier, _regressor, _metadata
            )

        model_results = cached_snapshot_predictions(
            prediction_cache_key, listings,
            research_classifier, research_regressor, model_metadata
        )
        properties = properties.join(model_results)
except Exception as exc:
    research_classifier = research_regressor = model_metadata = None
    missing_models = []
    model_load_error = str(exc)
else:
    model_load_error = None

# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================

def available_values(df, column):
    if column not in df.columns:
        return []
    return sorted(df[column].dropna().astype(str).unique().tolist())


def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:4px 0 12px 0;">
            <div style="font-size:32px;font-weight:750;color:{DARK};line-height:1.1;">Airbnb</div>
            <div style="font-size:25px;font-weight:750;color:{ACCENT};line-height:1.1;">Analytics</div>
            <div style="font-size:11px;color:#555;margin-top:8px;">SUMMER AVAILABILITY PREDICTION</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("### Navigation")
    page = st.segmented_control(
        "Navigate",
        options=["Dashboard", "ML Prediction", "Property Recommendations"],
        default="Dashboard",
        label_visibility="collapsed",
    )
    with st.expander("Dataset information", expanded=False):
        st.caption(f"Listings: {listings_source}")
        st.caption(f"Calendar: {calendar_source}")
        st.write(f"Listings loaded: {listing_count:,}")
        st.write(f"Calendar dates: {calendar_days:,}")
    st.divider()
    st.markdown("### Calendar snapshot")
    if pd.notna(calendar_min) and pd.notna(calendar_max):
        st.write(f"{calendar_min:%d %b %Y} – {calendar_max:%d %b %Y}")
    else:
        st.write("Date range unavailable")

# ============================================================
# 5. DASHBOARD
# ============================================================

if page == "Dashboard":
    st.title("Airbnb Performance Dashboard")
    st.caption(
        "Tasmania, Australia | Listing characteristics, observed calendar labels, "
        "and research-model predictions"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Listings", f"{listing_count:,}")
    m2.metric("Calendar Days", f"{calendar_days:,}")
    m3.metric(
        "Property Types",
        f"{properties['property_type'].nunique():,}"
        if "property_type" in properties else "N/A",
    )
    m4.metric(
        "Neighbourhoods",
        f"{properties['neighbourhood_cleansed'].nunique():,}"
        if "neighbourhood_cleansed" in properties else "N/A",
    )

    with st.expander("How is the observed classification calculated?"):
        st.latex(r"S \\geq N + 0.20")
        st.write(
            "The observed target uses December–February as summer and all other "
            "months as non-summer. A listing is labelled only when its calendar "
            "contains all 90 summer dates and 275 non-summer dates."
        )

    st.markdown("### Deep Dive")
    left, right = st.columns(2)
    with left:
        st.markdown("**Property Type Distribution**")
        if "property_type" in properties:
            counts = (
                properties["property_type"].fillna("Unknown")
                .value_counts().head(12).rename_axis("Property Type")
                .reset_index(name="Listings")
            )
            fig = px.bar(counts, x="Property Type", y="Listings")
            fig.update_traces(marker_color=ACCENT)
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Property type is not available.")

    with right:
        st.markdown("**Room Type Distribution**")
        if "room_type" in properties:
            counts = (
                properties["room_type"].fillna("Unknown")
                .value_counts().rename_axis("Room Type")
                .reset_index(name="Listings")
            )
            fig = px.bar(counts, x="Room Type", y="Listings")
            fig.update_traces(marker_color=DARK)
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Room type is not available.")

    st.markdown("### Availability Classification Distribution")
    observed_col, predicted_col = st.columns(2)

    with observed_col:
        st.markdown("**Calendar-observed target**")
        observed = properties["availability_classification"].fillna(
            "Insufficient calendar coverage"
        ).value_counts().rename_axis("Classification").reset_index(name="Listings")
        fig = px.bar(observed, x="Classification", y="Listings", color="Classification")
        fig.update_layout(showlegend=False, height=340, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Calculated from calendar availability; requires complete 90/275-day coverage.")

    with predicted_col:
        st.markdown("**Research pipeline predictions**")
        if "pipeline_availability_classification" in properties:
            predicted = (
                properties["pipeline_availability_classification"]
                .value_counts().rename_axis("Predicted Classification")
                .reset_index(name="Listings")
            )
            fig = px.bar(
                predicted, x="Predicted Classification", y="Listings",
                color="Predicted Classification"
            )
            fig.update_layout(showlegend=False, height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "Predicted from listing attributes by the saved BU Random Forest "
                "using the validation-selected threshold."
            )
        else:
            st.warning(
                "Research model predictions are unavailable. Export the models "
                "from the Modeling notebook and place them in the models/ folder."
            )

    if "pipeline_predicted_price" in properties:
        st.markdown("### Predicted Nightly Price Distribution")
        price_data = properties["pipeline_predicted_price"].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if not price_data.empty:
            fig = px.histogram(
                price_data, nbins=40,
                labels={"value": "Predicted nightly price (AUD)", "count": "Listings"},
            )
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
            p1, p2, p3 = st.columns(3)
            p1.metric("Mean predicted price", f"A${price_data.mean():,.2f}")
            p2.metric("Median predicted price", f"A${price_data.median():,.2f}")
            p3.metric("Listings with price predictions", f"{len(price_data):,}")

# ============================================================
# 6. ML PREDICTION
# ============================================================

elif page == "ML Prediction":
    st.title("Machine Learning Prediction")
    st.caption("Choose from the model pipelines exported to the models/ folder.")

    if model_load_error:
        st.error(f"Could not load research models: {model_load_error}")
        st.stop()
    if missing_models:
        st.warning(
            "The model files are not present. Run the final model-export cell "
            "in the Modeling notebook and place the exported files in models/."
        )
        st.code(
            "models/\n"
            "├── summer_availability_classifier.joblib\n"
            "├── nightly_price_regressor.joblib\n"
            "└── model_metadata.json"
        )
        st.stop()

    # Discover model artifacts. Prefer the explicit task folders so root-level
    # compatibility copies do not appear as duplicate choices.
    def display_model_name(name):
        cleaned = str(name).replace("_", " ").replace("-", " ").strip()
        aliases = {
            "bu": "BU",
            "ml": "ML",
            "rmse": "RMSE",
        }
        return " ".join(
            aliases.get(word.lower(), word.capitalize())
            for word in cleaned.split()
        )

    def discover_model_files(task):
        folder_name = "classifiers" if task == "classification" else "regressors"
        folder = Path("models") / folder_name
        files = {}

        if folder.exists():
            for artifact in sorted(folder.glob("*.joblib")):
                files[display_model_name(artifact.stem)] = artifact

        # Keep the original selected-model artifacts as a fallback.
        base_path = CLASSIFIER_PATH if task == "classification" else REGRESSOR_PATH
        metadata_key = "classification_model" if task == "classification" else "regression_model"
        if base_path.exists() and not files:
            files[display_model_name(model_metadata.get(metadata_key, base_path.stem))] = base_path

        return files

    classifier_files = discover_model_files("classification")
    regressor_files = discover_model_files("regression")
    if not classifier_files or not regressor_files:
        st.error(
            "No fitted classifier or regressor artifacts were found. "
            "Export the models into models/classifiers/ and models/regressors/."
        )
        st.stop()

    classifier_names = list(classifier_files.keys())
    regressor_names = list(regressor_files.keys())

    # Prefer the selected models recorded in metadata.
    default_classifier_raw = str(model_metadata.get("classification_model", ""))
    default_regressor_raw = str(model_metadata.get("regression_model", ""))
    default_classifier_name = display_model_name(default_classifier_raw)
    default_regressor_name = display_model_name(default_regressor_raw)

    classifier_default_index = (
        classifier_names.index(default_classifier_name)
        if default_classifier_name in classifier_names else 0
    )
    regressor_default_index = (
        regressor_names.index(default_regressor_name)
        if default_regressor_name in regressor_names else 0
    )

    selector_col1, selector_col2 = st.columns(2)
    with selector_col1:
        selected_classifier_name = st.selectbox(
            "Classifier",
            classifier_names,
            index=classifier_default_index,
            key="ml_classifier_choice",
            help="Choose the fitted classification pipeline."
        )
    with selector_col2:
        selected_regressor_name = st.selectbox(
            "Regressor",
            regressor_names,
            index=regressor_default_index,
            key="ml_regressor_choice",
            help="Choose the fitted regression pipeline."
        )

    selected_classifier_path = classifier_files[selected_classifier_name]
    selected_regressor_path = regressor_files[selected_regressor_name]

    try:
        selected_classifier = joblib.load(selected_classifier_path)
        selected_regressor = joblib.load(selected_regressor_path)
    except Exception as exc:
        st.error(f"Could not load the selected model: {exc}")
        st.stop()

    threshold_map = model_metadata.get("classification_thresholds", {})
    classifier_stem = selected_classifier_path.stem
    threshold = float(threshold_map.get(
        selected_classifier_name,
        threshold_map.get(
            classifier_stem,
            model_metadata.get("classification_threshold", 0.50)
            if selected_classifier_path.resolve() == CLASSIFIER_PATH.resolve()
            else 0.50
        )
    ))

    st.caption(f"Classification threshold: {threshold:.0%}")

    st.markdown("### Property attributes")
    st.caption(
        "Fill in the attributes you know. You can leave fields blank; "
        "the fitted pipeline will fill missing numeric values with training medians "
        "and missing categorical values with the most frequent training category."
    )

    cls_features = model_metadata["classification_features"]
    reg_features = model_metadata["regression_features"]
    all_features = list(dict.fromkeys(cls_features + reg_features))

    # Infer each feature's type from the selected fitted pipelines.
    def pipeline_feature_types(pipeline):
        numeric = set()
        categorical = set()
        try:
            transformer = pipeline.named_steps["preprocessor"]
            for name, _, columns in transformer.transformers_:
                if name == "numeric":
                    numeric.update(list(columns))
                elif name == "categorical":
                    categorical.update(list(columns))
        except Exception:
            pass
        return numeric, categorical

    cls_numeric, cls_categorical = pipeline_feature_types(selected_classifier)
    reg_numeric, reg_categorical = pipeline_feature_types(selected_regressor)
    numeric_features = cls_numeric | reg_numeric
    categorical_features = cls_categorical | reg_categorical

    def friendly_label(field):
        return str(field).replace("_", " ").strip().title()

    def options_for_feature(field):
        if field not in listings.columns:
            return []
        values = (
            listings[field].dropna().astype(str).str.strip()
            .loc[lambda values: values.ne("")]
            .value_counts().index.tolist()
        )
        # Limit very high-cardinality dropdowns; these are filters, not free-text IDs.
        return values[:100]

    input_values = {}
    with st.form("research_prediction_form"):
        st.markdown("**Enter the available property details**")
        columns = st.columns(3)
        for index, field in enumerate(all_features):
            column = columns[index % 3]
            label = friendly_label(field)

            with column:
                if field in categorical_features or (
                    field not in numeric_features and field in listings.columns
                    and (
                        pd.api.types.is_object_dtype(listings[field])
                        or pd.api.types.is_string_dtype(listings[field])
                        or pd.api.types.is_categorical_dtype(listings[field])
                        or pd.api.types.is_bool_dtype(listings[field])
                    )
                ):
                    options = options_for_feature(field)
                    if options:
                        selected = st.selectbox(
                            label,
                            [""] + options,
                            index=0,
                            key=f"ml_attr_{field}",
                            format_func=lambda value: (
                                "Leave blank" if value == "" else display_model_name(value)
                            )
                        )
                        input_values[field] = np.nan if selected == "" else selected
                    else:
                        input_values[field] = st.text_input(
                            label, value="", key=f"ml_attr_{field}",
                            placeholder="Leave blank if unknown"
                        )
                        if input_values[field] == "":
                            input_values[field] = np.nan
                elif field in numeric_features or field in listings.columns and pd.api.types.is_numeric_dtype(listings[field]):
                    raw_value = st.text_input(
                        label, value="", key=f"ml_attr_{field}",
                        placeholder="Leave blank if unknown"
                    )
                    if raw_value.strip() == "":
                        input_values[field] = np.nan
                    else:
                        try:
                            input_values[field] = float(raw_value)
                        except ValueError:
                            st.warning(f"{label}: enter a valid number or leave it blank.")
                            input_values[field] = np.nan
                else:
                    raw_value = st.text_input(
                        label, value="", key=f"ml_attr_{field}",
                        placeholder="Leave blank if unknown"
                    )
                    input_values[field] = raw_value if raw_value.strip() else np.nan

        submitted = st.form_submit_button("Predict property", type="primary")

    if submitted:
        # Every predictor is supplied in the exact model feature schema.
        # Blank values remain NaN so the fitted imputers can process them.
        raw_values = {feature: np.nan for feature in set(cls_features + reg_features)}
        raw_values.update(input_values)
        input_raw = pd.DataFrame([raw_values])
        try:
            prepared_cls = prepare_listing_features(
                input_raw, cls_features, selected_classifier
            )
            prepared_reg = prepare_listing_features(
                input_raw, reg_features, selected_regressor
            )

            probabilities = selected_classifier.predict_proba(prepared_cls)[0]
            classes = list(selected_classifier.classes_)
            if 1 not in classes:
                raise ValueError("Selected classifier does not contain positive class 1.")

            summer_probability = float(probabilities[classes.index(1)])
            prediction = int(summer_probability >= threshold)
            predicted_price = float(selected_regressor.predict(prepared_reg)[0])

            label = "Summer-focused" if prediction == 1 else "Not summer-focused"
            a, b, c = st.columns(3)
            a.metric("Availability", label)
            b.metric("Summer probability", f"{summer_probability:.1%}")
            c.metric("Predicted nightly price", f"A${predicted_price:,.2f}")

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


# ============================================================
# 7. PROPERTY RECOMMENDATIONS
# ============================================================

elif page == "Property Recommendations":
    st.title("Property Recommendations")
    st.caption("Filter existing listings using the research pipeline's predictions.")

    if "pipeline_availability_classification" not in properties:
        st.warning(
            "Recommendations based on the trained model require the exported "
            "classification and regression pipelines in the models/ folder."
        )
        st.stop()

    with st.form("recommendation_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            neighbourhoods = st.multiselect(
                "Preferred neighbourhoods",
                available_values(properties, "neighbourhood_cleansed"),
            )
        with c2:
            property_types = st.multiselect(
                "Property types", available_values(properties, "property_type")
            )
        with c3:
            room_types = st.multiselect(
                "Room types", available_values(properties, "room_type")
            )

        c4, c5, c6 = st.columns(3)
        with c4:
            min_guests = st.number_input(
                "Minimum guest capacity", min_value=1, max_value=30, value=2
            )
        with c5:
            preference = st.selectbox(
                "Pipeline-predicted availability",
                [
                    "Any classification",
                    "Summer-concentrated availability",
                    "Not summer-concentrated",
                ],
            )
        with c6:
            min_probability = st.slider(
                "Minimum summer probability",
                min_value=0.0, max_value=1.0, value=0.0, step=0.05,
            )
        submitted = st.form_submit_button("Find recommended properties", type="primary")

    if submitted:
        recs = properties.copy()
        if neighbourhoods:
            recs = recs[recs["neighbourhood_cleansed"].isin(neighbourhoods)]
        if property_types:
            recs = recs[recs["property_type"].isin(property_types)]
        if room_types:
            recs = recs[recs["room_type"].isin(room_types)]
        if "accommodates" in recs:
            recs = recs[safe_numeric(recs["accommodates"]) >= min_guests]
        if preference != "Any classification":
            recs = recs[
                recs["pipeline_availability_classification"] == preference
            ]
        recs = recs[
            recs["pipeline_summer_probability"] >= min_probability
        ]

        if preference == "Summer-concentrated availability":
            recs = recs.sort_values(
                ["pipeline_summer_probability", "accommodates"],
                ascending=[False, False], na_position="last"
            )
        elif preference == "Not summer-concentrated":
            recs = recs.sort_values(
                ["pipeline_summer_probability", "accommodates"],
                ascending=[True, False], na_position="last"
            )
        else:
            recs = recs.sort_values(
                ["pipeline_summer_probability", "accommodates"],
                ascending=[False, False], na_position="last"
            )

        st.markdown(f"### {len(recs):,} matching properties")
        if "listing_url" not in recs.columns:
            st.warning("The listings dataset does not contain a listing_url column.")
        elif recs.empty:
            st.info("No properties match those filters. Try broadening your search.")
        else:
            for _, item in recs.head(100).iterrows():
                with st.container(border=True):
                    listing_id = item.get("id", "")
                    listing_url = str(item.get("listing_url", "")).strip()
                    title = item.get("name")
                    if pd.isna(title) or not str(title).strip():
                        title = f"Airbnb listing {listing_id}"
                    # Put the clickable URL immediately after the listing ID.
                    id_col, link_col = st.columns([1, 3])
                    with id_col:
                        st.caption(f"Listing ID: {listing_id}")
                    with link_col:
                        if listing_url and listing_url.lower() != "nan":
                            st.markdown(f"[Open Airbnb listing]({listing_url})")
                        else:
                            st.caption("Listing URL unavailable")
                    st.markdown(f"**{title}**")
                    details = []
                    for field, label in [
                        ("neighbourhood_cleansed", "Location"),
                        ("property_type", "Property"),
                        ("room_type", "Room"),
                        ("accommodates", "Guests"),
                        ("bedrooms", "Bedrooms"),
                    ]:
                        value = item.get(field)
                        if pd.notna(value):
                            details.append(f"{label}: {value}")
                    st.caption(" · ".join(details))
                    metric1, metric2, metric3 = st.columns(3)
                    raw_prediction = item.get("pipeline_availability_classification", "N/A")
                    short_prediction = {
                        "Summer-concentrated availability": "Summer-focused",
                        "Not summer-concentrated": "Not summer-focused",
                    }.get(raw_prediction, raw_prediction)
                    metric1.metric("Availability", short_prediction)
                    metric2.metric("Summer probability", f"{float(item.get('pipeline_summer_probability', 0)):.0%}")
                    price = item.get("pipeline_predicted_price")
                    metric3.metric(
                        "Predicted nightly price",
                        f"A${float(price):,.2f}" if pd.notna(price) else "N/A"
                    )
            if len(recs) > 100:
                st.caption("Showing the first 100 matches. Download the CSV for all results.")

        display_columns = [
            "id", "name", "neighbourhood_cleansed", "property_type",
            "room_type", "accommodates", "bedrooms",
            "pipeline_availability_classification",
            "pipeline_summer_probability", "pipeline_predicted_price",
            "listing_url",
        ]
        display_columns = [c for c in display_columns if c in recs.columns]
        display_df = recs[display_columns].rename(columns={
            "id": "Listing ID", "name": "Property Name",
            "neighbourhood_cleansed": "Neighbourhood",
            "property_type": "Property Type", "room_type": "Room Type",
            "accommodates": "Guest Capacity", "bedrooms": "Bedrooms",
            "pipeline_availability_classification": "Pipeline Prediction",
            "pipeline_summer_probability": "Summer Probability",
            "pipeline_predicted_price": "Predicted Nightly Price (AUD)",
            "listing_url": "Airbnb Listing",
        })
        st.download_button(
            "Download recommendations (CSV)",
            data=display_df.to_csv(index=False).encode("utf-8"),
            file_name="airbnb_pipeline_recommendations.csv",
            mime="text/csv",
        )
    else:
        st.info("Choose your preferences and select **Find recommended properties**.")

# ============================================================
# 8. FOOTER
# ============================================================

st.divider()
st.caption(
    "Tasmania Airbnb Analytics | Inside Airbnb snapshot | "
    "Observed labels are calendar-derived; model outputs are predictions."
)
