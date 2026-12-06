"""Streamlit demo for medical insurance cost prediction (T40).

Run from `03_SourceCode/`:

    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from model_utils import MAX_AGE, RAW_COLUMNS, load_dataset
from train_model import MODEL_PATH, train_and_save

st.set_page_config(
    page_title="Dự đoán chi phí bảo hiểm y tế",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

REGIONS = ["northeast", "northwest", "southeast", "southwest"]
REGION_LABELS = {
    "northeast": "Northeast",
    "northwest": "Northwest",
    "southeast": "Southeast",
    "southwest": "Southwest",
}
SEX_LABELS = {"female": "Nữ", "male": "Nam"}
SMOKER_LABELS = {"no": "Không", "yes": "Có"}

DEFAULTS = {
    "age": 30,
    "sex": "female",
    "bmi": 25.0,
    "children": 0,
    "smoker": "no",
    "region": "northeast",
}

PRESETS = {
    "Người trẻ, không hút thuốc": {
        "age": 28,
        "sex": "female",
        "bmi": 22.5,
        "children": 0,
        "smoker": "no",
        "region": "northeast",
    },
    "Gia đình, BMI cao": {
        "age": 45,
        "sex": "male",
        "bmi": 34.0,
        "children": 2,
        "smoker": "no",
        "region": "southeast",
    },
    "Người hút thuốc, BMI cao": {
        "age": 45,
        "sex": "male",
        "bmi": 35.0,
        "children": 2,
        "smoker": "yes",
        "region": "southeast",
    },
}


@st.cache_resource(show_spinner="Đang tải mô hình...")
def get_bundle() -> dict:
    """Load the persisted model, training it once if the artifact is absent."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train_and_save(verbose=False)


def apply_preset() -> None:
    name = st.session_state.get("preset_name")
    if name in PRESETS:
        for key, value in PRESETS[name].items():
            st.session_state[key] = value


def main() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.8rem; padding-bottom: 2rem; max-width: 1180px; }
        .hero {
            background: linear-gradient(120deg, #ecfdf5 0%, #f0fdfa 55%, #ffffff 100%);
            border: 1px solid #ccfbf1;
            border-radius: 1.2rem;
            padding: 1.5rem 1.8rem;
            margin-bottom: 1.2rem;
        }
        .hero h1 { margin: 0.25rem 0 0.35rem 0; font-size: 2.15rem; color: #0f172a; }
        .hero p { margin: 0; color: #475569; font-size: 1.02rem; }
        .pill {
            display: inline-block;
            background: #0f766e;
            color: white;
            border-radius: 999px;
            padding: 0.22rem 0.7rem;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }
        .result-card {
            background: linear-gradient(135deg, #0f766e 0%, #115e59 100%);
            color: white;
            border-radius: 1.1rem;
            padding: 1.35rem 1.5rem 1.2rem 1.5rem;
            box-shadow: 0 12px 30px rgba(15, 118, 110, 0.22);
            margin-bottom: 0.9rem;
        }
        .result-eyebrow {
            font-size: 0.72rem;
            letter-spacing: 0.08em;
            opacity: 0.85;
            font-weight: 700;
        }
        .result-value { font-size: 2.7rem; font-weight: 800; line-height: 1.15; margin: 0.2rem 0; }
        .result-note { font-size: 0.86rem; opacity: 0.9; }
        .empty-card {
            border: 1.5px dashed #99f6e4;
            border-radius: 1.1rem;
            padding: 2.2rem 1.5rem;
            text-align: center;
            color: #64748b;
            background: #f8fafc;
        }
        .small-note { color: #64748b; font-size: 0.84rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    bundle = get_bundle()
    model = bundle["model"]
    meta = bundle["metadata"]
    validation = meta["validation"]

    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.markdown("### 🏥 Insurance Cost")
        st.caption("Demo mô hình hồi quy · Nhóm 21 · 68PM1")
        st.divider()
        st.markdown("**Mô hình đang dùng**")
        st.write(meta["model_name"])
        params = meta["params"]
        st.caption(
            f"{params['n_estimators']} cây · max_depth={params['max_depth']} · "
            f"max_features={params['max_features']}"
        )
        st.divider()
        st.metric("Test RMSE", f"${validation['test_rmse']:,.0f}")
        st.metric("Test R²", f"{validation['test_r2']:.4f}")
        st.metric("Dữ liệu huấn luyện", f"{meta['training_rows']:,} hồ sơ")
        st.divider()
        st.caption("Nguồn: Medical Cost Personal Dataset")
        st.caption("Đồ án học máy · Trần Tùng")

    # ---------------- Header ----------------
    st.markdown(
        """
        <div class="hero">
            <span class="pill">DEMO T40 · RANDOM FOREST</span>
            <h1>Dự đoán chi phí bảo hiểm y tế</h1>
            <p>Nhập hồ sơ cá nhân để ước tính <b>charges</b> (USD) bằng mô hình
            Random Forest đã tinh chỉnh ở T28.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_predict, tab_model, tab_about = st.tabs(
        ["🔮 Dự đoán", "📊 Mô hình & dữ liệu", "ℹ️ Giới thiệu"]
    )

    # ---------------- Prediction tab ----------------
    with tab_predict:
        st.selectbox(
            "Chọn nhanh hồ sơ mẫu",
            ["Tự nhập", *PRESETS.keys()],
            key="preset_name",
            on_change=apply_preset,
            help="Chọn một hồ sơ có sẵn để điền nhanh các trường bên dưới.",
        )

        left, right = st.columns([1.05, 0.95], gap="large")

        with left:
            with st.form("profile_form", border=True):
                st.markdown("##### Hồ sơ đầu vào")
                col_a, col_b = st.columns(2)
                with col_a:
                    age = st.slider("Tuổi", 18, MAX_AGE, key="age")
                    bmi = st.number_input(
                        "BMI (kg/m²)",
                        min_value=15.0,
                        max_value=55.0,
                        step=0.1,
                        key="bmi",
                    )
                    children = st.slider(
                        "Số con / người phụ thuộc", 0, 5, key="children"
                    )
                with col_b:
                    sex = st.selectbox(
                        "Giới tính",
                        ["female", "male"],
                        key="sex",
                        format_func=lambda value: SEX_LABELS[value],
                    )
                    smoker = st.radio(
                        "Hút thuốc",
                        ["no", "yes"],
                        key="smoker",
                        horizontal=True,
                        format_func=lambda value: SMOKER_LABELS[value],
                    )
                    region = st.selectbox(
                        "Khu vực",
                        REGIONS,
                        key="region",
                        format_func=lambda value: REGION_LABELS[value],
                    )
                submitted = st.form_submit_button(
                    "Dự đoán chi phí", type="primary", width="stretch"
                )

            if submitted:
                record = pd.DataFrame(
                    [
                        {
                            "age": age,
                            "sex": sex,
                            "bmi": bmi,
                            "children": children,
                            "smoker": smoker,
                            "region": region,
                        }
                    ],
                    columns=RAW_COLUMNS,
                )
                st.session_state["prediction"] = float(model.predict(record)[0])
                st.session_state["last_record"] = record.iloc[0].to_dict()

        with right:
            if "prediction" not in st.session_state:
                st.markdown(
                    """
                    <div class="empty-card">
                        <h3 style="margin-top:0;color:#0f766e;">Sẵn sàng dự đoán</h3>
                        <p>Điền hồ sơ bên trái rồi bấm <b>Dự đoán chi phí</b>.</p>
                        <p class="small-note">Bạn cũng có thể chọn một hồ sơ mẫu ở phía trên.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                prediction = st.session_state["prediction"]
                record = st.session_state["last_record"]
                avg = meta["target_stats"]["mean"]
                delta = prediction - avg
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-eyebrow">CHI PHÍ Y TẾ DỰ ĐOÁN</div>
                        <div class="result-value">${prediction:,.0f}</div>
                        <div class="result-note">Sai số điển hình ±${validation['test_rmse']:,.0f}
                        (RMSE trên test set)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.metric(
                    "Chi phí trung bình của dữ liệu",
                    f"${avg:,.0f}",
                    f"Chênh lệch: {delta:+,.0f} USD ({delta / avg:+.1%})",
                    delta_color="off",
                )
                st.progress(
                    min(prediction / meta["target_stats"]["max"], 1.0),
                    text=(
                        "Vị trí trong dải charges của dữ liệu "
                        f"(0 – ${meta['target_stats']['max']:,.0f})"
                    ),
                )
                st.caption(
                    f"Hồ sơ: {record['age']} tuổi · {SEX_LABELS[record['sex']]} · "
                    f"BMI {record['bmi']:.1f} · {record['children']} con · "
                    f"hút thuốc: {SMOKER_LABELS[record['smoker']].lower()} · "
                    f"{REGION_LABELS[record['region']]}"
                )
                current = pd.DataFrame([record], columns=RAW_COLUMNS)
                if not current.equals(
                    pd.DataFrame(
                        [
                            {
                                "age": age,
                                "sex": sex,
                                "bmi": bmi,
                                "children": children,
                                "smoker": smoker,
                                "region": region,
                            }
                        ],
                        columns=RAW_COLUMNS,
                    )
                ):
                    st.info(
                        "Thông tin đã thay đổi — bấm **Dự đoán chi phí** để cập nhật kết quả.",
                        icon="ℹ️",
                    )

        if "prediction" in st.session_state:
            prediction = st.session_state["prediction"]
            record = st.session_state["last_record"]
            base = pd.DataFrame([record], columns=RAW_COLUMNS)

            no_smoke = base.copy()
            no_smoke["smoker"] = "no"
            pred_no_smoke = float(model.predict(no_smoke)[0])

            bmi_25 = base.copy()
            bmi_25["bmi"] = 25.0
            pred_bmi_25 = float(model.predict(bmi_25)[0])

            st.markdown("#### Phân tích nhanh (what-if)")
            st.caption(
                "Cùng các yếu tố khác, thay đổi một đặc điểm để xem chi phí dự đoán thay đổi thế nào."
            )
            w1, w2, w3 = st.columns(3)
            w1.metric(
                "Nếu không hút thuốc",
                f"${pred_no_smoke:,.0f}",
                f"{pred_no_smoke - prediction:+,.0f} USD",
                delta_color="inverse",
            )
            w2.metric(
                "Nếu BMI = 25",
                f"${pred_bmi_25:,.0f}",
                f"{pred_bmi_25 - prediction:+,.0f} USD",
                delta_color="inverse",
            )
            scenarios = {
                "Hiện tại": prediction,
                "Không hút thuốc": pred_no_smoke,
                "BMI = 25": pred_bmi_25,
            }
            age_increase = min(5, MAX_AGE - record["age"])
            if age_increase:
                older = base.assign(age=record["age"] + age_increase)
                pred_older = float(model.predict(older)[0])
                age_label = f"Thêm {age_increase} tuổi"
                scenarios[age_label] = pred_older
                w3.metric(
                    f"Nếu {age_label.lower()}",
                    f"${pred_older:,.0f}",
                    f"{pred_older - prediction:+,.0f} USD",
                    delta_color="inverse",
                )
            else:
                w3.caption(f"Hồ sơ đã đạt giới hạn {MAX_AGE} tuổi của mô hình demo.")

            compare = pd.DataFrame(scenarios.items(), columns=["Kịch bản", "Dự đoán (USD)"])
            st.bar_chart(
                compare,
                x="Kịch bản",
                y="Dự đoán (USD)",
                horizontal=True,
                color="#0f766e",
                height=260,
                sort=False,
            )

    # ---------------- Model tab ----------------
    with tab_model:
        st.subheader("Hiệu năng mô hình")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("CV RMSE", f"${validation['cv_rmse']:,.0f}", border=True)
        m2.metric("Test RMSE", f"${validation['test_rmse']:,.0f}", border=True)
        m3.metric("Test MAE", f"${validation['test_mae']:,.0f}", border=True)
        m4.metric("Test R²", f"{validation['test_r2']:.4f}", border=True)
        st.caption(
            "CV: 5-fold trên tập train. Test: đánh giá một lần trên 20% holdout "
            "(268 hồ sơ) ở T28. Mô hình demo được huấn luyện lại trên 100% dữ liệu."
        )

        st.subheader("10 đặc trưng quan trọng nhất")
        fi = (
            pd.DataFrame(meta["feature_importance"])
            .head(10)
            .set_index("feature")["importance"]
        )
        st.bar_chart(fi, horizontal=True, height=330, sort=False, color="#0f766e")
        st.caption(
            "Feature importance toàn cục của Random Forest, không phải mức đóng góp "
            "cho một hồ sơ cụ thể."
        )

        st.subheader("Dữ liệu huấn luyện")
        df = load_dataset()
        st.dataframe(df.head(8), width="stretch", hide_index=True)
        st.caption(
            f"{len(df):,} hồ sơ sau khi bỏ 1 dòng trùng lặp · "
            f"{df.shape[1]} cột · target: charges (USD)"
        )

    # ---------------- About tab ----------------
    with tab_about:
        st.subheader("Pipeline")
        st.markdown(
            """
            1. **Feature engineering** (`add_demo_features`): tạo `bmi_category`,
               `age_group`, `smoker_bmi`.
            2. **Tiền xử lý** (`ColumnTransformer`): biến số được impute median +
               `StandardScaler`; biến phân loại được impute most-frequent +
               `OneHotEncoder(drop="first")`.
            3. **Mô hình**: `RandomForestRegressor` với bộ siêu tham số tốt nhất
               từ T28 (`n_estimators=500`, `max_depth=20`, `max_features=0.5`,
               `max_samples=0.85`, `min_samples_leaf=8`).
            4. Toàn bộ bước nằm trong một `Pipeline`, nhận trực tiếp DataFrame
               6 cột gốc khi dự đoán.
            """
        )

        st.subheader("Chống rò rỉ dữ liệu")
        st.markdown(
            """
            - Chia train/test **trước** mọi bước xử lý.
            - Impute / scale / encode / feature engineering nằm trong Pipeline.
            - CV và tìm siêu tham số **chỉ trên train**.
            - Test set chỉ dùng **một lần** để đánh giá mô hình thắng CV.
            """
        )

        st.subheader("Giới hạn")
        st.markdown(
            """
            - Dữ liệu nhỏ (1.337 hồ sơ), không có thông tin bệnh án, thời gian
              hoặc bối cảnh Việt Nam.
            - Đây là bài toán học máy phục vụ học tập, **không dùng** để ra quyết
              định bảo hiểm hoặc y tế.
            - RMSE test ±4.311 USD là sai số điển hình, không phải khoảng tin cậy
              95%; sai số có thể lớn hơn với hồ sơ ngoài phân phối huấn luyện.
            """
        )

        st.code(
            "streamlit run app.py\n"
            "python demo_predict.py --age 45 --sex male --bmi 35 --children 2 "
            "--smoker yes --region southeast",
            language="bash",
        )


if __name__ == "__main__":
    main()
