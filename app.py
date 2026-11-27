"""
KRISHIMITRA AI - a trusted, multilingual farming companion.
"""

import io
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from services.database import (
    delete_observation,
    export_csv,
    initialize_database,
    list_observations,
    save_feedback,
    save_observation,
)
from services.expert_connect import EXPERT_SOURCES
from services.image_quality import assess_image
from services.predictor import analyze_prediction, load_class_names, load_model, preprocess_image
from services.smartgrow import GUIDES
from services.translation_service import load_language
from services.voice_service import text_assistant_reply
from services.weather_service import (
    WeatherServiceError,
    build_weather_advisory,
    format_local_time,
    get_current_weather,
    get_daily_forecast,
    get_hourly_forecast,
    get_weather_data,
    interpret_weather_code,
    search_locations,
)


BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="KRISHIMITRA AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :section { scroll-margin-top: 2rem; }
    .stApp { background: #F7FBF8; }
    [data-testid="stSidebar"] { background: #14532D; }
    [data-testid="stSidebar"] * { color: #FFFFFF; }
    h1, h2, h3 { color: #14532D; }
    .main-card {
        background: white; border: 1px solid #DCFCE7; border-radius: 18px;
        padding: 1.2rem; box-shadow: 0 4px 18px rgba(20,83,45,.08);
    }
    .brand-mark {
        background: #166534; color: white; border-radius: 14px;
        padding: 1rem; text-align: center; font-weight: 700;
    }
    .metric-card {
        background: #F0FDF4; border-left: 5px solid #EA580C;
        border-radius: 12px; padding: 1rem;
    }
    .stButton button { border-radius: 12px; min-height: 44px; }
    </style>
    """,
    unsafe_allow_html=True,
)

initialize_database()

if "language" not in st.session_state:
    st.session_state.language = "en"

language_names = {"en": "English", "te": "తెలుగు", "hi": "हिन्दी"}
st.sidebar.markdown('<div class="brand-mark">🌿 KRISHIMITRA AI</div>', unsafe_allow_html=True)
st.sidebar.caption("Your Trusted, Multilingual Farming Companion")
st.session_state.language = st.sidebar.selectbox(
    "Language / భాష / भाषा",
    options=list(language_names),
    format_func=lambda code: language_names[code],
    index=list(language_names).index(st.session_state.language),
)

translations = load_language(st.session_state.language)

page_options = [
    translations["home"],
    translations["profile"],
    translations["leaf_scan"],
    translations["passport"],
    translations["smartgrow"],
    translations["timeline"],
    translations["voice"],
    translations["weather"],
    translations["expert"],
    translations["feedback"],
    translations["about"],
]

if "page" not in st.session_state:
    st.session_state.page = page_options[0]
page = st.sidebar.radio("Navigation", page_options, index=page_options.index(st.session_state.page) if st.session_state.page in page_options else 0)
st.session_state.page = page


@st.cache_resource
def load_cnn():
    return load_model()


model = None
model_error = None
try:
    model = load_cnn()
except Exception as error:
    model_error = str(error)


def format_class_name(class_name):
    crop, disease = class_name.split("___", 1)
    crop = crop.replace("_", " ")
    disease = disease.replace("_", " ").strip()
    return crop, disease


def render_home():
    st.title("🌿 KRISHIMITRA AI")
    st.subheader("Your Trusted, Multilingual Farming Companion")
    st.write("A practical crop-observation companion combining a 25-class CNN, local records and official agricultural resources.")

    col1, col2, col3 = st.columns(3)
    col1.markdown('<div class="metric-card"><b>Leaf scan</b><br>Image analysis</div>', unsafe_allow_html=True)
    col2.markdown('<div class="metric-card"><b>Local records</b><br>SQLite timeline</div>', unsafe_allow_html=True)
    col3.markdown('<div class="metric-card"><b>Guidance</b><br>English, Telugu and Hindi</div>', unsafe_allow_html=True)

    st.divider()
    if model_error:
        st.error("LOCAL CNN MODEL: UNAVAILABLE")
    else:
        st.success("LOCAL CNN MODEL: AVAILABLE")

    st.subheader("Latest observations")
    latest = list_observations()[:5]
    if latest:
        for record in latest:
            st.write(f"**{record['observed_at']}** - {record['crop'] or 'Unknown crop'} - {record['predicted_class'] or 'No prediction'}")
    else:
        st.caption("No observations saved yet.")

    st.subheader("Supported crops")
    st.write("Apple · Corn (Maize) · Grape · Potato · Tomato")
    st.warning(translations["limitation"])


def render_profile():
    st.header("👩‍🌾 " + translations["profile"])
    if "farmer_profile" not in st.session_state:
        st.session_state.farmer_profile = {"nickname": "", "region": "", "language": st.session_state.language}
    profile = st.session_state.farmer_profile
    profile["nickname"] = st.text_input("Display name or plot nickname", profile["nickname"])
    profile["region"] = st.text_input("Region or district", profile["region"])
    st.info("Personal identity details are optional and are not required for leaf analysis.")


def render_leaf_scan():
    st.header("📸 " + translations["leaf_scan"])
    st.info(
        "Supported model categories: Apple, Corn (Maize), Grape, Potato and Tomato. "
        "The 25 supported disease/healthy classes are listed below. Uploads may be new "
        "photographs; they do not need to exist in the training or testing folders."
    )
    with st.expander("View the 25 supported classes"):
        for class_name in load_class_names():
            crop, disease = format_class_name(class_name)
            st.write(f"- {crop}: {disease}")

    uploaded = st.file_uploader(translations["upload"], type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Supported formats: JPG, JPEG and PNG. Maximum size: 10 MB.")
        return

    image_bytes = uploaded.getvalue()
    if len(image_bytes) > 10 * 1024 * 1024:
        st.error("Image size must be 10 MB or less.")
        return
    quality = assess_image(image_bytes, uploaded.name)
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except UnidentifiedImageError:
        st.error("The uploaded file is not a valid image.")
        return

    st.image(image, caption="Uploaded leaf", use_container_width=True)
    status = "Good" if quality["quality_status"] == "Good" else "Needs improvement"
    st.caption(f"Quick quality status: {status}")
    st.caption(
        f"File format: {quality['file_format_status']} · "
        f"File size: {quality['file_size_bytes'] / (1024 * 1024):.2f} MB"
    )
    if quality["quality_status"] != "Good":
        st.warning(quality["instructions"])

    st.session_state.passport = {
        "image_status": quality["image_status"],
        "quality_status": quality["quality_status"],
        "brightness_status": quality["brightness_status"],
        "brightness": quality.get("brightness"),
        "sharpness_status": quality["sharpness_status"],
        "sharpness": quality.get("sharpness"),
        "resolution_status": quality["resolution_status"],
        "resolution": f"{quality.get('width')} × {quality.get('height')}",
        "file_format_status": quality["file_format_status"],
        "file_format": quality["file_format"],
        "file_size_status": quality["file_size_status"],
        "file_size_bytes": quality["file_size_bytes"],
        "model_availability": "Model available" if model_error is None else "Model unavailable",
        "prediction_status": "Prediction not run",
        "score": None,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    if st.button(translations["predict"], type="primary", use_container_width=True):
        if model is None:
            st.error("Prediction unavailable because the local model could not be loaded.")
            return
        with st.spinner("Analyzing the leaf image..."):
            predictions = model.predict(preprocess_image(image), verbose=0)[0]
        if predictions.shape != (25,) or not np.all(np.isfinite(predictions)):
            st.error("The model did not return valid prediction output.")
            st.session_state.passport["prediction_status"] = "Prediction failed"
            return
        index = int(np.argmax(predictions))
        names = load_class_names()
        predicted = names[index]
        score = float(predictions[index] * 100)
        crop, disease = format_class_name(predicted)
        top_indices = np.argsort(predictions)[::-1][:3]
        uncertainty = analyze_prediction(predictions, quality)
        st.session_state.passport.update({
            "prediction_status": "Prediction successful",
            "score": score,
            "uncertainty_status": uncertainty["status"],
            "unknown_status": uncertainty["unknown_status"],
            "uncertainty_reason": uncertainty["reason"],
            "validation_status": "Prediction not independently validated",
        })
        st.session_state.latest_prediction = {
            "crop": crop,
            "disease": disease,
            "predicted_class": predicted,
            "score": score,
            "filename": uploaded.name,
            "quality_status": quality["quality_status"],
        }

        st.divider()
        st.subheader("🌱 Prediction Results")
        if uncertainty["possible_unknown"]:
            st.error(
                "⚠️ Unknown / Unsupported Image warning: this image may be unsuitable or "
                "outside the model's supported workflow. The model can still output a class "
                "by design, but this warning does not prove or disprove its identity."
            )
            st.warning(uncertainty["reason"])
        else:
            st.info(
                "This image passed the preliminary quality and separation checks. "
                "It still requires independent verification."
            )

        if disease.casefold() == "healthy":
            st.success("✅ The model classified this image as Healthy.")
        else:
            st.warning(f"⚠️ Model classification: {disease}")
        st.metric("Model prediction score", f"{score:.2f}%")
        st.caption("Softmax score; it is not independently verified accuracy.")
        st.caption(
            "Preliminary uncertainty status: "
            f"{uncertainty['status']}. Top-score separation: "
            f"{uncertainty['margin'] * 100:.2f} percentage points."
        )
        st.subheader("Top 3 predictions")
        for rank, top_index in enumerate(top_indices, start=1):
            top_crop, top_disease = format_class_name(names[top_index])
            top_score = float(predictions[top_index] * 100)
            st.write(f"**{rank}. {top_crop} - {top_disease}**")
            st.progress(float(np.clip(top_score / 100, 0, 1)))
            st.caption(f"Model score: {top_score:.2f}%")

        st.divider()
        consent = st.checkbox(translations["save_consent"])
        nickname = st.text_input("Optional plant or plot nickname")
        notes = st.text_area("Optional farmer notes")
        if consent and st.button(translations["save"], use_container_width=True):
            save_observation({
                "crop": crop,
                "nickname": nickname,
                "filename": uploaded.name,
                "image_quality_status": quality["quality_status"],
                "model_availability": "Model available",
                "predicted_class": predicted,
                "model_score": score,
                "model_version": "model1.h5",
                "validation_status": "Prediction not independently validated",
                "farmer_notes": notes,
            })
            st.success("Observation saved locally. " + translations["not_save_photos"])


def render_passport():
    st.header("🛡️ " + translations["passport"])
    passport = st.session_state.get("passport")
    if not passport:
        st.info("Upload an image in Leaf Health Scan to create a reliability passport.")
        return
    items = [
        ("Image Status", passport["image_status"]),
        ("Image Quality", passport["quality_status"]),
        ("File Format", f"{passport['file_format_status']} ({passport['file_format']})"),
        ("File Size", f"{passport['file_size_status']} — {passport['file_size_bytes'] / (1024 * 1024):.2f} MB"),
        ("Brightness Status", passport["brightness_status"]),
        ("Sharpness Status", passport["sharpness_status"]),
        ("Resolution Status", passport["resolution_status"]),
        ("Model Availability", passport["model_availability"]),
        ("Prediction Availability", passport["prediction_status"]),
        ("Prediction Score", f"{passport['score']:.2f}% " if passport["score"] is not None else "Not available"),
        ("Prediction Uncertainty", passport.get("uncertainty_status", "Not assessed")),
        ("Unknown / Unsupported Status", passport.get("unknown_status", "Not assessed")),
        ("Uncertainty Reason", passport.get("uncertainty_reason", "Not assessed")),
        ("Model Version", "model1.h5"),
        ("Scan Timestamp", passport["timestamp"]),
        ("Validation Status", passport.get("validation_status", "Prediction not independently validated")),
    ]
    for label, value in items:
        st.markdown(f'<div class="main-card"><b>{label}</b><br>{value}</div>', unsafe_allow_html=True)
        st.write("")


def render_smartgrow():
    st.header("🌾 " + translations["smartgrow"])
    crop = st.selectbox("Crop", ["Apple", "Corn (Maize)", "Grape", "Potato", "Tomato", "General"])
    region = st.text_input("Region / district")
    stage = st.selectbox("Growth stage", ["Seedling", "Vegetative", "Flowering", "Fruit development", "All growth stages"])
    language = st.selectbox("Preferred language", ["English", "Telugu", "Hindi"])
    context = st.text_area("General observation context")
    st.subheader("Educational guidance")
    for guide in GUIDES:
        if guide["crop"] == "All crops" or crop in guide["crop"]:
            html = (
                '<div class="main-card">'
                f'<h3>{guide["title"]}</h3><p>{guide["content"]}</p>'
                f'<b>Source:</b> {guide["source"]}<br>'
                f'<a href="{guide["url"]}" target="_blank">{guide["url"]}</a><br>'
                f'<b>Review date:</b> {guide["review_date"]}<br>'
                f'<b>Status:</b> {guide["verification"]}</div>'
            )
            st.markdown(html, unsafe_allow_html=True)
            st.write("")
    st.warning("This is general educational information, not a pesticide prescription or verified diagnosis.")


def render_timeline():
    st.header("📅 " + translations["timeline"])
    records = list_observations()
    search = st.text_input("Search")
    crop_filter = st.selectbox("Filter by crop", [""] + sorted({r["crop"] for r in records if r["crop"]}))
    col1, col2 = st.columns(2)
    date_from = col1.date_input("From", value=None)
    date_to = col2.date_input("To", value=None)
    filtered = list_observations(
        crop=crop_filter or None,
        date_from=date_from.isoformat() if date_from else None,
        date_to=date_to.isoformat() if date_to else None,
        search=search or None,
    )
    if not filtered:
        st.info("No observations match the current filters.")
    else:
        for record in filtered:
            with st.expander(f"{record['observed_at']} — {record['crop'] or 'Unknown crop'}"):
                st.write(f"**Nickname:** {record['nickname'] or 'Not provided'}")
                st.write(f"**Filename:** {record['filename'] or 'Not recorded'}")
                st.write(f"**Image quality:** {record['image_quality_status'] or 'Not recorded'}")
                st.write(f"**Predicted class:** {record['predicted_class'] or 'No prediction'}")
                st.write(f"**Model score:** {record['model_score']:.2f}% " if record["model_score"] is not None else "**Model score:** Not available")
                st.write(f"**Model:** {record['model_version'] or 'Not recorded'}")
                st.write(f"**Validation:** {record['validation_status'] or 'Not recorded'}")
                st.write(f"**Notes:** {record['farmer_notes'] or 'No notes'}")
                if st.button("Delete record", key=f"delete-{record['id']}"):
                    delete_observation(record["id"])
                    st.success("Observation deleted.")
                    st.rerun()
        st.download_button("Export CSV", export_csv(filtered), "krishimitra_observations.csv", "text/csv")

    st.divider()
    st.subheader("Compare two saved observations")
    if len(filtered) >= 2:
        left = st.selectbox("Observation A", filtered, format_func=lambda r: f"{r['observed_at']} — {r['crop']}", key="left")
        right = st.selectbox("Observation B", filtered, format_func=lambda r: f"{r['observed_at']} — {r['crop']}", key="right")
        col_a, col_b = st.columns(2)
        col_a.write(left)
        col_b.write(right)
        st.caption("This comparison uses saved metadata only. It does not prove that a plant improved or deteriorated; uploaded photos are not retained.")
    else:
        st.info("Save at least two observations to compare metadata.")


def render_voice():
    st.header("🎙️ " + translations["voice"])
    st.info("Text assistant fallback is active. Browser speech transcription and speech synthesis are not connected.")
    question = st.text_area("Ask or correct the recognized text")
    if st.button("Use text assistant"):
        reply = text_assistant_reply(question, st.session_state.language)
        st.success(reply)


def render_weather():
    st.header("🌦️ " + translations["weather"])
    st.caption("Genuine model-based forecast data from Open-Meteo. Weather is not a disease diagnosis.")

    @st.cache_data(ttl="30m", max_entries=100)
    def cached_location_search(query):
        return search_locations(query, count=5)

    @st.cache_data(ttl="10m", max_entries=100)
    def cached_weather(latitude, longitude, forecast_days):
        return get_weather_data(latitude, longitude, forecast_days)

    with st.container(border=True):
        st.subheader("Location search")
        location_query = st.text_input(
            "Country, state, district, city, town or village",
            placeholder="Example: Anantapur, Andhra Pradesh, India",
            key="weather_location_query",
        )
        search_clicked = st.button("Search locations", type="primary", width="stretch")

    if search_clicked:
        if not location_query.strip():
            st.warning("Enter a location to search.")
        else:
            try:
                st.session_state.weather_search_results = cached_location_search(location_query.strip())
            except WeatherServiceError as error:
                st.error(str(error))
                st.session_state.weather_search_results = []

    results = st.session_state.get("weather_search_results", [])
    if results:
        st.subheader("Select a matching location")
        options = {
            f"{item.get('name', 'Unknown')}, "
            f"{item.get('admin2') or item.get('admin1') or '—'}, "
            f"{item.get('admin1') or '—'}, {item.get('country') or '—'} "
            f"[{item['latitude']:.4f}, {item['longitude']:.4f}]": item
            for item in results
        }
        selected_label = st.radio(
            "Matching locations",
            list(options),
            index=None,
            key="weather_location_choice",
        )
        if selected_label is not None:
            st.session_state.weather_selected_location = options[selected_label]

    location = st.session_state.get("weather_selected_location")
    if location is None:
        st.info("Search for a location, then explicitly select the correct match before weather is retrieved.")
        return

    forecast_days = st.slider("Forecast duration", 1, 16, 7, key="weather_forecast_days")
    if st.button("Refresh weather", width="stretch"):
        cached_location_search.clear()
        cached_weather.clear()
        st.session_state.pop("weather_selected_weather", None)

    try:
        weather = st.session_state.get("weather_selected_weather")
        weather_key = (
            location["latitude"],
            location["longitude"],
            forecast_days,
        )
        if weather is None or st.session_state.get("weather_selected_weather_key") != weather_key:
            with st.spinner("Retrieving the latest weather forecast..."):
                weather = cached_weather(*weather_key)
            st.session_state.weather_selected_weather = weather
            st.session_state.weather_selected_weather_key = weather_key
    except WeatherServiceError as error:
        st.error(str(error))
        return

    location_name = location.get("name", "Unknown location")
    region = ", ".join(
        value for value in (
            location.get("admin2"),
            location.get("admin1"),
            location.get("country"),
        ) if value
    )
    st.subheader("Current conditions")
    st.caption(f"{location_name}, {region} · Local timezone: {weather['timezone']}")

    current = get_current_weather(weather)
    code = current.get("weather_code")
    condition = interpret_weather_code(code)
    st.markdown(f"### {condition['icon']} {condition['description']}")

    def metric_value(key, unit):
        value = current.get(key)
        return f"{value:.1f} {unit}" if isinstance(value, (int, float)) else "Unavailable"

    metric_columns = st.columns(5)
    metric_columns[0].metric("Temperature", metric_value("temperature_2m", "°C"), border=True)
    metric_columns[1].metric("Feels like", metric_value("apparent_temperature", "°C"), border=True)
    metric_columns[2].metric("Humidity", metric_value("relative_humidity_2m", "%"), border=True)
    metric_columns[3].metric("Rainfall", metric_value("rain", "mm"), border=True)
    metric_columns[4].metric("Precipitation", metric_value("precipitation", "mm"), border=True)

    metric_columns = st.columns(4)
    metric_columns[0].metric("Cloud cover", metric_value("cloud_cover", "%"), border=True)
    metric_columns[1].metric("Wind", metric_value("wind_speed_10m", "km/h"), border=True)
    metric_columns[2].metric("Wind gusts", metric_value("wind_gusts_10m", "km/h"), border=True)
    direction = current.get("wind_direction_10m")
    metric_columns[3].metric(
        "Wind direction",
        f"{direction:.0f}°" if isinstance(direction, (int, float)) else "Unavailable",
        border=True,
    )

    hourly = get_hourly_forecast(weather)
    if hourly:
        st.subheader("Hourly forecast")
        hourly_dates = sorted({str(row["time"])[:10] for row in hourly})
        hourly_date = st.segmented_control("Forecast date", hourly_dates, key="weather_hourly_date")
        if hourly_date:
            hourly_rows = [row for row in hourly if str(row["time"]).startswith(hourly_date)]
            chart_rows = [
                {
                    "Time": format_local_time(row["time"]),
                    "Temperature (°C)": row["temperature_2m"],
                    "Humidity (%)": row["relative_humidity_2m"],
                    "Rain probability (%)": row["precipitation_probability"],
                    "Precipitation (mm)": row["precipitation"],
                    "Wind (km/h)": row["wind_speed_10m"],
                }
                for row in hourly_rows
            ]
            chart_rows = [row for row in chart_rows if any(value is not None for value in row.values())]
            if chart_rows:
                st.line_chart(
                    chart_rows,
                    x="Time",
                    y=["Temperature (°C)", "Humidity (%)"],
                    alt="Hourly temperature and humidity forecast",
                )
                st.dataframe(
                    hourly_rows,
                    hide_index=True,
                    column_config={
                        "time": "Forecast time",
                        "temperature_2m": st.column_config.NumberColumn("Temperature (°C)", format="%.1f"),
                        "relative_humidity_2m": st.column_config.NumberColumn("Humidity (%)", format="%d"),
                        "precipitation_probability": st.column_config.NumberColumn("Rain probability (%)", format="%d"),
                        "precipitation": st.column_config.NumberColumn("Precipitation (mm)", format="%.1f"),
                        "wind_speed_10m": st.column_config.NumberColumn("Wind (km/h)", format="%.1f"),
                        "description": "Condition",
                        "icon": "Icon",
                    },
                    alt="Hourly weather forecast table",
                )

    daily = get_daily_forecast(weather)
    if daily:
        st.subheader("Daily forecast")
        cards = st.columns(min(4, len(daily)))
        for index, row in enumerate(daily):
            with cards[index % len(cards)]:
                with st.container(border=True):
                    st.markdown(f"**{row['icon']} {row['date']}**")
                    st.write(row["description"])
                    st.write(f"High / low: {row['temperature_2m_max']}° / {row['temperature_2m_min']}° C")
                    st.write(f"Rain probability: {row['precipitation_probability_max']}%")
                    st.write(f"Precipitation: {row['precipitation_sum']} mm")
                    st.write(f"Max wind: {row['wind_speed_10m_max']} km/h")
                    st.caption(f"Sunrise: {format_local_time(row['sunrise'])}")
                    st.caption(f"Sunset: {format_local_time(row['sunset'])}")

        st.subheader("Forecast charts")
        chart_columns = st.columns(2)
        chart_columns[0].line_chart(
            [
                {
                    "Date": row["date"],
                    "Maximum": row["temperature_2m_max"],
                    "Minimum": row["temperature_2m_min"],
                }
                for row in daily
            ],
            x="Date",
            y=["Maximum", "Minimum"],
            alt="Daily maximum and minimum temperature variation",
        )
        chart_columns[1].bar_chart(
            [{"Date": row["date"], "Rain probability (%)": row["precipitation_probability_max"]} for row in daily],
            x="Date",
            y="Rain probability (%)",
            alt="Daily rain probability",
        )
        chart_columns = st.columns(2)
        chart_columns[0].bar_chart(
            [{"Date": row["date"], "Precipitation (mm)": row["precipitation_sum"]} for row in daily],
            x="Date",
            y="Precipitation (mm)",
            alt="Expected daily precipitation",
        )
        chart_columns[1].line_chart(
            [{"Date": row["date"], "Max wind (km/h)": row["wind_speed_10m_max"]} for row in daily],
            x="Date",
            y="Max wind (km/h)",
            alt="Maximum daily wind speed",
        )

    st.subheader("Smart weather advisory")
    crop = st.selectbox("Selected crop", ["Tomato", "Potato", "Apple", "Corn (Maize)", "Grape", "General"], key="weather_advisory_crop")
    growth_stage = st.selectbox("Crop growth stage", ["Seedling", "Vegetative", "Flowering", "Fruiting", "Harvest", "General"], key="weather_advisory_stage")
    advisory = build_weather_advisory(
        weather,
        crop,
        region,
        growth_stage,
    )
    st.info(advisory["scope"])
    advisory_items = (
        ("Rain outlook", advisory["rain_outlook"]),
        ("Irrigation context", advisory["irrigation_context"]),
        ("Wind outlook", advisory["wind_outlook"]),
        ("Temperature outlook", advisory["temperature_outlook"]),
        ("Humidity outlook", advisory["humidity_outlook"]),
    )
    for title, text in advisory_items:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)
    st.caption(
        f"Source: {advisory['metadata_source']} · Review status: {advisory['metadata_review']} · "
        f"Region: {region} · Language: {advisory['metadata_language']}"
    )
    st.warning("Weather information does not prove that a crop disease is present or caused by a weather condition.")

    st.subheader("Weather alerts")
    st.info("No verified official weather alerts source is currently connected.")
    st.markdown("[Check an official India Meteorological Department source](https://mausam.imd.gov.in/)")

    st.subheader("Weather data source")
    grid_latitude = weather.get("latitude")
    grid_longitude = weather.get("longitude")
    st.markdown(
        f"- **Selected location:** {location_name}, {region}\n"
        f"- **Forecast-grid coordinates:** {grid_latitude}, {grid_longitude}\n"
        "- **Weather source:** Open-Meteo model-based conditions\n"
        f"- **Retrieved at:** {weather['retrieved_at']} (application retrieval time)\n"
        f"- **Timezone:** {weather['timezone']}"
    )
    if abs(grid_latitude - location["latitude"]) > 0.01 or abs(grid_longitude - location["longitude"]) > 0.01:
        st.caption("The forecast grid can represent an area several kilometres from the searched coordinates.")
    st.markdown("[Weather data provided by Open-Meteo](https://open-meteo.com/)")


def render_expert():
    st.header("🤝 " + translations["expert"])
    state = st.selectbox("State", ["Andhra Pradesh", "Telangana", "Karnataka", "Tamil Nadu", "Kerala"], key="expert-state")
    district = st.text_input("District", key="expert-district")
    st.caption("Official agricultural resources")
    for source in EXPERT_SOURCES:
        html = (
            '<div class="main-card">'
            f'<b>{source["organization"]}</b><br>{source["location"]}<br>'
            f'{source["contact"]}<br>'
            f'<a href="{source["website"]}" target="_blank">{source["website"]}</a><br>'
            f'Last verified: {source["last_verified"]}</div>'
        )
        st.markdown(html, unsafe_allow_html=True)
        st.write("")
    summary = st.text_area("Observation summary to prepare")
    share = st.checkbox("I permit sharing this summary with another party")
    if share:
        st.info("Sharing is not performed automatically. Copy and send the summary only through a trusted official channel.")
    st.download_button("Download observation summary", summary or "No summary prepared.", "krishimitra_observation_summary.txt")


def render_feedback():
    st.header("💬 " + translations["feedback"])
    helpful = st.radio("Was this information helpful?", ["Yes", "No"], horizontal=True)
    report = st.checkbox("Report potentially incorrect information")
    text = st.text_area("Optional feedback")
    if st.button("Submit feedback"):
        save_feedback(helpful, text, report)
        st.success("Feedback saved locally.")
    st.divider()
    st.subheader("Administrative feedback review")
    if st.checkbox("Show locally stored feedback"):
        from services.database import list_feedback
        records = list_feedback()
        if records:
            for record in records:
                st.write(record)
        else:
            st.caption("No feedback records.")
    st.warning("User satisfaction is not proof of scientific diagnostic accuracy.")


def render_about():
    st.header("ℹ️ " + translations["about"])
    st.subheader("KRISHIMITRA AI")
    st.write("Your Trusted, Multilingual Farming Companion")
    st.write("**Student Developer & Integration:** SAVALAPURAM GUNAKARA RAO")
    st.write("**Institution:** AITAM College, Tekkali, Andhra Pradesh")
    st.write("**Original CNN model contributor:** S. Senthamil Selvan")
    st.markdown("[Original GitHub repository](https://github.com/selvan-01/Plant-Leaf-Disease-Detection-CNN)")
    st.warning(translations["limitation"])
    st.write("The integration does not claim ownership of the original model, dataset or pretrained weights.")


renderers = {
    translations["home"]: render_home,
    translations["profile"]: render_profile,
    translations["leaf_scan"]: render_leaf_scan,
    translations["passport"]: render_passport,
    translations["smartgrow"]: render_smartgrow,
    translations["timeline"]: render_timeline,
    translations["voice"]: render_voice,
    translations["weather"]: render_weather,
    translations["expert"]: render_expert,
    translations["feedback"]: render_feedback,
    translations["about"]: render_about,
}
renderers[page]()

st.divider()
st.caption("KRISHIMITRA AI · Student Developer & Integration: SAVALAPURAM GUNAKARA RAO")
