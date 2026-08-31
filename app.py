from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Файлын байршлыг апп ажиллуулсан газраас үл хамааран тогтвортой байлгана.
DATA_PATH = Path(__file__).with_name("osdata.csv")
MAPPING_PATH = Path(__file__).with_name("district_mapping.json")

st.set_page_config(page_title="Байрны үнэ таамаглагч", page_icon="🏠", layout="wide")


@st.cache_data
def load_and_clean_data() -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    """Өгөгдлийг уншиж, буруу үнэ болон хэт зөрүүтэй мөрүүдийг цэвэрлэнэ."""
    data = pd.read_csv(DATA_PATH)
    required_columns = ["Үнэ", "Талбай", "Давхар", "Ашиглалтын он", "Дүүрэг"]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Дутуу багана байна: {', '.join(missing_columns)}")

    data = data[required_columns].copy()
    original_rows = len(data)
    for column in required_columns:
        if column != "Дүүрэг":
            data[column] = pd.to_numeric(data[column], errors="coerce")
    data["Дүүрэг"] = data["Дүүрэг"].astype("string").str.strip()

    # Үнэ, талбай, давхар, оны хоосон болон боломжгүй утгыг хасна.
    valid_mask = (
        data["Үнэ"].notna()
        & (data["Үнэ"] > 0)
        & data["Талбай"].notna()
        & (data["Талбай"] > 0)
        & data["Давхар"].notna()
        & (data["Ашиглалтын он"].notna())
        & data["Дүүрэг"].notna()
        & (data["Дүүрэг"] != "")
    )
    data = data.loc[valid_mask].copy()
    invalid_rows = original_rows - len(data)

    # 10 дахин их/бага бичигдсэн үнийг м2-ийн үнээр илрүүлнэ.
    data["м2 үнэ"] = data["Үнэ"] / data["Талбай"]
    median_price_per_sqm = data["м2 үнэ"].median()
    outlier_mask = data["м2 үнэ"].between(
        median_price_per_sqm / 10, median_price_per_sqm * 10
    )
    outlier_rows = int((~outlier_mask).sum())
    data = data.loc[outlier_mask].drop(columns="м2 үнэ")

    # Дүүргийн анхны нэр/кодыг өөрчлөхгүйгээр тогтмол тоон mapping үүсгэн хадгална.
    district_values = sorted(data["Дүүрэг"].unique().tolist())
    district_mapping = {value: index for index, value in enumerate(district_values)}
    data["Дүүрэг"] = data["Дүүрэг"].map(district_mapping).astype(int)
    MAPPING_PATH.write_text(
        json.dumps(district_mapping, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cleaning_summary = {
        "original_rows": original_rows,
        "invalid_rows": invalid_rows,
        "outlier_rows": outlier_rows,
        "clean_rows": len(data),
    }
    return data, district_mapping, cleaning_summary


@st.cache_resource
def train_model(data: pd.DataFrame) -> tuple[Pipeline, float, float]:
    """Цэвэр өгөгдлөөр загвар сургаж, тестийн хэмжүүрийг буцаана."""
    features = ["Талбай", "Давхар", "Ашиглалтын он", "Дүүрэг"]
    x_train, x_test, y_train, y_test = train_test_split(
        data[features], data["Үнэ"], test_size=0.2, random_state=42
    )

    numeric_features = ["Талбай", "Давхар", "Ашиглалтын он"]
    categorical_features = ["Дүүрэг"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
            (
                "district",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300, random_state=42, min_samples_leaf=2, n_jobs=-1
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    return model, mean_absolute_error(y_test, predictions), r2_score(y_test, predictions)


st.title("Байрны үнэ таамаглагч")
st.caption("Цэвэрлэсэн өгөгдөл дээр Random Forest загвараар тооцоолсон дүн")

try:
    data, district_mapping, cleaning_summary = load_and_clean_data()
    model, mae, r2 = train_model(data)
except Exception as error:
    st.error(f"Апп ажиллахад алдаа гарлаа: {error}")
    st.stop()

metric_columns = st.columns(4)
metric_columns[0].metric("Цэвэр өгөгдөл", f"{cleaning_summary['clean_rows']:,} мөр")
metric_columns[1].metric("Хассан мөр", f"{cleaning_summary['invalid_rows'] + cleaning_summary['outlier_rows']:,}")
metric_columns[2].metric("Дундаж алдаа (MAE)", f"{mae:,.0f} ₮")
metric_columns[3].metric("Тайлбарлах чадвар (R²)", f"{r2:.3f}")

st.divider()
input_column, result_column = st.columns([1, 1.4])
with input_column:
    st.subheader("Байрны мэдээлэл")
    with st.form("prediction_form"):
        area = st.number_input("Талбай (м²)", min_value=1.0, max_value=1000.0, value=60.0, step=1.0)
        floor = st.number_input("Давхар", min_value=1, max_value=100, value=8, step=1)
        year = st.number_input("Ашиглалтын он", min_value=1900, max_value=2100, value=2015, step=1)
        district_label = st.selectbox("Дүүрэг", list(district_mapping.keys()))
        submitted = st.form_submit_button("Үнэ таамаглах", type="primary", use_container_width=True)

with result_column:
    st.subheader("Таамагласан үнэ")
    if submitted:
        input_data = pd.DataFrame(
            {
                "Талбай": [area],
                "Давхар": [floor],
                "Ашиглалтын он": [year],
                "Дүүрэг": [district_mapping[district_label]],
            }
        )
        predicted_price = float(model.predict(input_data)[0])
        st.success(f"{predicted_price:,.0f} ₮")
        st.caption(f"Оруулсан дүүрэг: {district_label}")
    else:
        st.info("Зүүн талд мэдээллээ оруулаад товч дарна уу.")

with st.expander("Өгөгдөл цэвэрлэгээ ба дүүргийн mapping"):
    st.write(
        f"0/хоосон эсвэл боломжгүй утгатай {cleaning_summary['invalid_rows']} мөр, "
        f"м²-ийн медианаас 10 дахин зөрсөн {cleaning_summary['outlier_rows']} мөрийг хассан."
    )
    st.json(district_mapping)
    st.caption(f"Mapping нь {MAPPING_PATH.name} файлд хадгалагдсан.")
