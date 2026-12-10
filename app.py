import os
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

CSV_PATH = "diabetes_data.csv"

# ---------------------------------------------------------
# 1. БЕТТІ БАПТАУ ЖӘНЕ СТИЛЬ
# ---------------------------------------------------------
st.set_page_config(
    page_title="MedAnalytics KZ — Клиникалық диабет талдауы",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. ДЕРЕКТЕР ЖИЫНЫН ҚҰРУ, ЖҮКТЕУ ЖӘНЕ САҚТАУ (PANDAS)
# ---------------------------------------------------------
@st.cache_data
def generate_base_data():
    np.random.seed(42)
    n_samples = 1200

    age = np.random.randint(18, 85, n_samples)
    glucose = np.random.normal(118, 36, n_samples).clip(60, 280).astype(int)
    blood_pressure = np.random.normal(76, 13, n_samples).clip(45, 140).astype(int)
    bmi = np.round(np.random.normal(28.0, 6.8, n_samples).clip(15.0, 80.0), 1)
    insulin = np.random.normal(105, 62, n_samples).clip(15, 480).astype(int)
    dpf = np.round(np.random.exponential(0.45, n_samples).clip(0.05, 2.50), 2)

    sym_prob = 1 / (1 + np.exp(-(glucose - 135) / 18))
    polyuria = (np.random.rand(n_samples) < sym_prob).astype(int)
    polydipsia = (np.random.rand(n_samples) < sym_prob).astype(int)
    weight_loss = (np.random.rand(n_samples) < (sym_prob * 0.72)).astype(int)
    fatigue = (np.random.rand(n_samples) < (sym_prob * 0.85)).astype(int)
    blurred_vision = (np.random.rand(n_samples) < (sym_prob * 0.62)).astype(int)

    logits = (
        0.048 * (glucose - 115) +
        0.075 * (bmi - 25.0) +
        0.028 * (age - 40) +
        0.015 * (blood_pressure - 78) +
        0.70 * (dpf - 0.35) +
        1.15 * polyuria +
        1.20 * polydipsia +
        0.80 * weight_loss +
        0.55 * fatigue +
        0.65 * blurred_vision +
        np.random.normal(0, 0.75, n_samples)
    )
    outcome = (logits > 1.1).astype(int)

    df = pd.DataFrame({
        "Жасы": age,
        "Глюкоза (мг/дл)": glucose,
        "Қан қысымы (мм сын.бағ.)": blood_pressure,
        "BMI": bmi,
        "Инсулин (мкЕд/мл)": insulin,
        "Тұқым қуалаушылық (DPF)": dpf,
        "Полиурия": polyuria,
        "Полидипсия": polydipsia,
        "Салмақ жоғалту": weight_loss,
        "Әлсіздік": fatigue,
        "Көру бұлыңғырлығы": blurred_vision,
        "Диабет": outcome
    })

    return df.dropna().reset_index(drop=True)


def load_initial_dataset():
    if os.path.exists(CSV_PATH):
        loaded = pd.read_csv(CSV_PATH)
        if not loaded.empty and "Диабет" in loaded.columns:
            return loaded.dropna().reset_index(drop=True)
    base_df = generate_base_data()
    base_df.to_csv(CSV_PATH, index=False)
    return base_df


def save_dataset(data_df):
    data_df.to_csv(CSV_PATH, index=False)


if "dataset_df" not in st.session_state:
    st.session_state["dataset_df"] = load_initial_dataset().copy()

if "added_count" not in st.session_state:
    st.session_state["added_count"] = 0

df = st.session_state["dataset_df"]

# ---------------------------------------------------------
# 3. МОДЕЛЬДЕРДІ ОҚЫТУ ЖӘНЕ БАҒАЛАУ
# ---------------------------------------------------------
def train_models(data_df, version_tag):
    X = data_df.drop("Диабет", axis=1)
    y = data_df["Диабет"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train_scaled, y_train)
    lr_train_acc = round(accuracy_score(y_train, lr_model.predict(X_train_scaled)), 4)
    lr_pred = lr_model.predict(X_test_scaled)
    lr_prob = lr_model.predict_proba(X_test_scaled)[:, 1]

    rf_model = RandomForestClassifier(n_estimators=180, max_depth=7, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_train_acc = round(accuracy_score(y_train, rf_model.predict(X_train)), 4)
    rf_pred = rf_model.predict(X_test)
    rf_prob = rf_model.predict_proba(X_test)[:, 1]

    metrics_df = pd.DataFrame([
        {
            "Модель": "Logistic Regression",
            "Train Acc": lr_train_acc,
            "Test Accuracy": round(accuracy_score(y_test, lr_pred), 4),
            "Precision": round(precision_score(y_test, lr_pred), 4),
            "Recall": round(recall_score(y_test, lr_pred), 4),
            "F1-Score": round(f1_score(y_test, lr_pred), 4),
            "ROC-AUC": round(roc_auc_score(y_test, lr_prob), 4),
        },
        {
            "Модель": "Random Forest",
            "Train Acc": rf_train_acc,
            "Test Accuracy": round(accuracy_score(y_test, rf_pred), 4),
            "Precision": round(precision_score(y_test, rf_pred), 4),
            "Recall": round(recall_score(y_test, rf_pred), 4),
            "F1-Score": round(f1_score(y_test, rf_pred), 4),
            "ROC-AUC": round(roc_auc_score(y_test, rf_prob), 4),
        }
    ])

    cm_lr = confusion_matrix(y_test, lr_pred)
    cm_rf = confusion_matrix(y_test, rf_pred)

    coef_df = pd.DataFrame({
        "Көрсеткіш / Симптом": X.columns,
        "LogReg коэффициенті": np.round(lr_model.coef_[0], 3),
        "Random Forest маңыздылығы": np.round(rf_model.feature_importances_, 4)
    }).sort_values(by="Random Forest маңыздылығы", ascending=False)

    split_info = {
        "total": len(data_df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "lr_train_acc": lr_train_acc,
        "lr_test_acc": round(accuracy_score(y_test, lr_pred), 4),
        "rf_train_acc": rf_train_acc,
        "rf_test_acc": round(accuracy_score(y_test, rf_pred), 4),
        "version": version_tag
    }

    return lr_model, rf_model, scaler, metrics_df, cm_lr, cm_rf, coef_df, X.columns, split_info


lr_model, rf_model, scaler, metrics_df, cm_lr, cm_rf, coef_df, feature_cols, split_info = train_models(
    df, st.session_state["added_count"]
)

# ---------------------------------------------------------
# 4. КЛИНИКАЛЫҚ НОРМАЛАРДЫ ТАЛДАУ ФУНКЦИЯСЫ
# ---------------------------------------------------------
def analyze_clinical_indicators(age, glucose, bp, height_cm, weight_kg, bmi, insulin, dpf, symptoms_dict):
    findings = []

    if glucose >= 126:
        findings.append(("Глюкоза", f"{glucose} мг/дл", "Жоғары (≥126 мг/дл — диабеттік шектен жоғары)", "high"))
    elif glucose >= 100:
        findings.append(("Глюкоза", f"{glucose} мг/дл", "Аздап жоғары (100–125 мг/дл — предиабет аймағы)", "mod"))
    else:
        findings.append(("Глюкоза", f"{glucose} мг/дл", "Қалыпты (<100 мг/дл)", "low"))

    findings.append(("Бойы / Салмағы", f"{height_cm:.0f} см / {weight_kg:.1f} кг", "Антропометриялық көрсеткіштер", "low"))

    if bmi >= 30.0:
        findings.append(("BMI", f"{bmi:.1f}", "Семіздік (≥30.0 — метаболикалық қауіп жоғары)", "high"))
    elif bmi >= 25.0:
        findings.append(("BMI", f"{bmi:.1f}", "Артық салмақ (25.0–29.9)", "mod"))
    else:
        findings.append(("BMI", f"{bmi:.1f}", "Қалыпты (18.5–24.9)", "low"))

    if bp >= 90:
        findings.append(("Қан қысымы", f"{bp} мм сын.бағ.", "Жоғары (≥90 мм сын.бағ.)", "high"))
    elif bp >= 80:
        findings.append(("Қан қысымы", f"{bp} мм сын.бағ.", "Аздап жоғары (80–89 мм сын.бағ.)", "mod"))
    else:
        findings.append(("Қан қысымы", f"{bp} мм сын.бағ.", "Қалыпты (<80 мм сын.бағ.)", "low"))

    if age >= 45:
        findings.append(("Жасы", f"{age} жас", "Қосымша жас факторы (≥45 жас)", "mod"))
    else:
        findings.append(("Жасы", f"{age} жас", "Төмен жас тәуекелі (<45 жас)", "low"))

    if dpf >= 0.80:
        findings.append(("DPF", f"{dpf:.2f}", "Отбасылық бейімділік жоғары", "high"))
    elif dpf >= 0.40:
        findings.append(("DPF", f"{dpf:.2f}", "Орташа тұқым қуалаушылық ықтималдығы", "mod"))
    else:
        findings.append(("DPF", f"{dpf:.2f}", "Төмен бейімділік", "low"))

    active_syms = [name for name, val in symptoms_dict.items() if val]
    if len(active_syms) >= 3:
        findings.append(("Симптомдар", f"{len(active_syms)} белгі", ", ".join(active_syms), "high"))
    elif len(active_syms) >= 1:
        findings.append(("Симптомдар", f"{len(active_syms)} белгі", ", ".join(active_syms), "mod"))
    else:
        findings.append(("Симптомдар", "0 белгі", "Клиникалық симптомдар тіркелмеген", "low"))

    return findings

# ---------------------------------------------------------
# 5. БҮЙІРЛІК ПАНЕЛЬ (КӨРСЕТКІШТЕР ЖӘНЕ ЖАҢА ДЕРЕК ҚОСУ)
# ---------------------------------------------------------
st.sidebar.header("🩺 Пациент деректерін енгізу")

preset = st.sidebar.selectbox(
    "Клиникалық сценарий үлгісі:",
    [
        "Жеке енгізу",
        "1-сценарий: Қалыпты көрсеткіштер",
        "2-сценарий: Предиабет / Орташа қауіп",
        "3-сценарий: Айқын симптомдар + Жоғары глюкоза"
    ]
)

if preset == "1-сценарий: Қалыпты көрсеткіштер":
    def_age, def_glu, def_bp, def_height, def_weight, def_ins, def_dpf = 29, 88, 72, 172.0, 65.0, 75, 0.22
    def_sym = [False, False, False, False, False]
elif preset == "2-сценарий: Предиабет / Орташа қауіп":
    def_age, def_glu, def_bp, def_height, def_weight, def_ins, def_dpf = 48, 122, 84, 170.0, 82.0, 135, 0.52
    def_sym = [False, True, False, True, False]
elif preset == "3-сценарий: Айқын симптомдар + Жоғары глюкоза":
    def_age, def_glu, def_bp, def_height, def_weight, def_ins, def_dpf = 61, 194, 94, 168.0, 98.0, 220, 1.10
    def_sym = [True, True, True, True, True]
else:
    def_age, def_glu, def_bp, def_height, def_weight, def_ins, def_dpf = 36, 108, 76, 170.0, 72.0, 85, 0.35
    def_sym = [False, False, False, False, False]

st.sidebar.divider()
st.sidebar.subheader("Дене көрсеткіштері")
age = st.sidebar.slider("Жасы (жыл)", 18, 90, def_age)
glucose = st.sidebar.slider("Глюкоза деңгейі (мг/дл)", 50, 300, def_glu)
blood_pressure = st.sidebar.slider("Диастолалық қан қысымы (мм сын. бағ.)", 40, 150, def_bp)

height_cm = st.sidebar.number_input("Бойы (см)", min_value=100.0, max_value=None, value=def_height, step=1.0)
weight_kg = st.sidebar.number_input("Салмағы (кг)", min_value=20.0, max_value=None, value=def_weight, step=0.5)

calculated_bmi = round(weight_kg / ((height_cm / 100.0) ** 2), 1)
bmi = st.sidebar.number_input(
    "Дене салмағының индексі (BMI — бой мен салмақтан)",
    min_value=10.0,
    max_value=None,
    value=calculated_bmi,
    step=0.1
)

insulin = st.sidebar.slider("Инсулин (мкЕд/мл)", 10, 500, def_ins)
dpf = st.sidebar.number_input("Тұқым қуалаушылық коэффициенті (DPF)", min_value=0.01, max_value=None, value=def_dpf, step=0.05)

st.sidebar.subheader("Клиникалық симптомдар")
polyuria = st.sidebar.checkbox("Полиурия (жиі кіші дәретке бару)", value=def_sym[0])
polydipsia = st.sidebar.checkbox("Полидипсия (қатты шөлдеу)", value=def_sym[1])
weight_loss = st.sidebar.checkbox("Себепсіз салмақ жоғалту", value=def_sym[2])
fatigue = st.sidebar.checkbox("Тез шаршау / әлсіздік", value=def_sym[3])
blurred_vision = st.sidebar.checkbox("Көрудің бұлыңғырлануы", value=def_sym[4])

input_df = pd.DataFrame([[
    age, glucose, blood_pressure, bmi, insulin, dpf,
    int(polyuria), int(polydipsia), int(weight_loss), int(fatigue), int(blurred_vision)
]], columns=feature_cols)

# Жаңа дерек қосу (мәртебе модель болжамымен автоматты қойылады)
st.sidebar.divider()
st.sidebar.subheader("➕ Жаңа дерек қосу")
st.sidebar.caption("Мәртебе (0/1) модель болжамымен автоматты қойылады.")

if st.sidebar.button("➕ Жаңа деректі қосу", type="primary", use_container_width=True):
    scaled_now = scaler.transform(input_df)
    lr_p = float(lr_model.predict_proba(scaled_now)[0][1])
    rf_p = float(rf_model.predict_proba(input_df)[0][1])
    auto_label = 1 if ((lr_p + rf_p) / 2.0) >= 0.5 else 0

    new_row = input_df.copy()
    new_row["Диабет"] = auto_label

    updated_df = pd.concat([st.session_state["dataset_df"], new_row], ignore_index=True)
    st.session_state["dataset_df"] = updated_df
    save_dataset(updated_df)
    st.session_state["added_count"] += 1
    st.rerun()

if st.session_state["added_count"] > 0 or os.path.exists(CSV_PATH):
    if st.sidebar.button("↩️ Бастапқы деректерге қайтару", use_container_width=True):
        fresh_df = generate_base_data().copy()
        st.session_state["dataset_df"] = fresh_df
        save_dataset(fresh_df)
        st.session_state["added_count"] = 0
        st.rerun()

# ---------------------------------------------------------
# 6. БІР БЕТТЕГІ ТОЛЫҚ МЕДИЦИНАЛЫҚ ТАЛДАУ ЖӘНЕ НӘТИЖЕ
# ---------------------------------------------------------
st.title("🩺 MedAnalytics KZ: Диабет қаупін клиникалық және ML талдау")
st.markdown(
    "Дене көрсеткіштері мен симптомдар бойынша бинарлық жіктеу (`0/1`), екі модельдің ықтималдық "
    "болжамдарын салыстыру және көрсеткіштерді нормамен салыстыру бір бетте орындалады."
)

input_scaled = scaler.transform(input_df)
lr_prob = float(lr_model.predict_proba(input_scaled)[0][1] * 100)
rf_prob = float(rf_model.predict_proba(input_df)[0][1] * 100)
avg_prob = (lr_prob + rf_prob) / 2.0

lr_class = 1 if lr_prob >= 50 else 0
rf_class = 1 if rf_prob >= 50 else 0

symptoms_map = {
    "Полиурия": polyuria,
    "Полидипсия": polydipsia,
    "Салмақ жоғалту": weight_loss,
    "Әлсіздік": fatigue,
    "Көру бұлыңғырлығы": blurred_vision
}
findings = analyze_clinical_indicators(age, glucose, blood_pressure, height_cm, weight_kg, bmi, insulin, dpf, symptoms_map)

# --- БӨЛІМ 1: МОДЕЛЬДЕРДІҢ ЫҚТИМАЛДЫҚ БОЛЖАМЫ ЖӘНЕ ЖІКТЕУ ---
st.divider()
st.subheader("1. Модельдердің ықтималдық болжамдары және бинарлық жіктеу")

k1, k2, k3 = st.columns(3)

with k1:
    st.markdown("### 📈 Logistic Regression")
    st.metric("Диабет ықтималдығы", f"{lr_prob:.1f}%")
    st.progress(min(max(int(round(lr_prob)), 0), 100))
    if lr_class == 1:
        st.error("**Жіктеу: 1 — Жоғары қауіп**")
    else:
        st.success("**Жіктеу: 0 — Төмен қауіп**")

with k2:
    st.markdown("### 🌲 Random Forest")
    st.metric("Диабет ықтималдығы", f"{rf_prob:.1f}%")
    st.progress(min(max(int(round(rf_prob)), 0), 100))
    if rf_class == 1:
        st.error("**Жіктеу: 1 — Жоғары қауіп**")
    else:
        st.success("**Жіктеу: 0 — Төмен қауіп**")

with k3:
    st.markdown("### 🧬 Орташа аналитикалық баға")
    st.metric("Екі модельдің орташа ықтималдығы", f"{avg_prob:.1f}%")
    if avg_prob >= 65:
        st.error("**Қорытынды: Жоғары тәуекел — дәрігерлік тексеру ұсынылады**")
    elif avg_prob >= 35:
        st.warning("**Қорытынды: Орташа тәуекел — динамикалық бақылау қажет**")
    else:
        st.success("**Қорытынды: Төмен тәуекел — қалыпты шекке жақын**")

st.bar_chart(
    pd.DataFrame({
        "Модель": ["Logistic Regression", "Random Forest", "Орташа көрсеткіш"],
        "Ықтималдық (%)": [round(lr_prob, 1), round(rf_prob, 1), round(avg_prob, 1)]
    }).set_index("Модель"),
    height=240
)

# --- БӨЛІМ 2: КӨРСЕТКІШТЕРДІ КЛИНИКАЛЫҚ НОРМАМЕН САЛЫСТЫРУ ---
st.divider()
st.subheader("2. Көрсеткіштер мен симптомдарды клиникалық бағдармен салыстыру")

c_left, c_right = st.columns([1.2, 1])

with c_left:
    findings_rows = []
    for indicator, val_str, status_txt, level in findings:
        badge = "🔴 Назар аудару" if level == "high" else ("🟡 Шекаралық" if level == "mod" else "🟢 Қалыпты")
        findings_rows.append({
            "Көрсеткіш": indicator,
            "Мәні": val_str,
            "Бағалау": status_txt,
            "Күйі": badge
        })
    st.dataframe(pd.DataFrame(findings_rows), use_container_width=True, hide_index=True)

with c_right:
    st.markdown("**Пациенттің қазіргі көрсеткіштері:**")
    summary_patient = pd.DataFrame({
        "Мәні": [
            f"{age} жас",
            f"{glucose} мг/дл",
            f"{blood_pressure} мм сын.бағ.",
            f"{height_cm:.0f} см",
            f"{weight_kg:.1f} кг",
            f"{bmi:.1f}",
            f"{insulin} мкЕд/мл",
            f"{dpf:.2f}",
            int(polyuria),
            int(polydipsia),
            int(weight_loss),
            int(fatigue),
            int(blurred_vision)
        ]
    }, index=[
        "Жасы",
        "Глюкоза (мг/дл)",
        "Қан қысымы (мм сын.бағ.)",
        "Бойы (см)",
        "Салмағы (кг)",
        "BMI",
        "Инсулин (мкЕд/мл)",
        "Тұқым қуалаушылық (DPF)",
        "Полиурия",
        "Полидипсия",
        "Салмақ жоғалту",
        "Әлсіздік",
        "Көру бұлыңғырлығы"
    ])
    st.dataframe(summary_patient, use_container_width=True)

# --- БӨЛІМ 3: МОДЕЛЬДЕРДІҢ МЕТРИКАЛАРЫ, МАТРИЦАСЫ ЖӘНЕ БЕЛГІЛЕР МАҢЫЗДЫЛЫҒЫ ---
st.divider()
st.subheader("3. Модельдер сапасы, Оқыту / Тестілеу және факторлар салмағы")

st.table(metrics_df)
st.caption(
    "Медициналық скринингте **Recall (Сезімталдық)** ауруы бар адамды «сау» деп жіберіп алмау (False Negative азайту) "
    "үшін шешуші мәнге ие; **ROC-AUC** модельдің екі класты ажырату қабілетін көрсетеді."
)

m_col1, m_col2 = st.columns(2)

with m_col1:
    st.markdown(f"#### Шатасу матрицасы (Тест жиыны — {split_info['test_size']} жазба)")
    cm_choice = st.radio("Матрицаны көрсету:", ["Logistic Regression", "Random Forest"], horizontal=True)

    cm = cm_lr if cm_choice == "Logistic Regression" else cm_rf
    tr_acc = split_info["lr_train_acc"] if cm_choice == "Logistic Regression" else split_info["rf_train_acc"]
    te_acc = split_info["lr_test_acc"] if cm_choice == "Logistic Regression" else split_info["rf_test_acc"]

    st.caption(
        f"База: **{split_info['total']} жазба** (қосылған жаңа дерек: **+{st.session_state['added_count']}**) | "
        f"Оқыту: **{split_info['train_size']} (80%)**, Тестілеу: **{split_info['test_size']} (20%)**."
    )

    cm_table = pd.DataFrame(
        cm,
        index=["Нақты: Диабет жоқ (0)", "Нақты: Диабет бар (1)"],
        columns=["Болжам: 0", "Болжам: 1"]
    )
    st.dataframe(cm_table, use_container_width=True)

    tn, fp, fn, tp = cm.ravel()
    total_correct = tn + tp
    total_all = cm.sum()

    st.markdown("**Оқыту және тестілеу талдауы:**")
    st.write(
        f"* **Оқыту vs Тестілеу дәлдігі:** Оқыту жиынында — **{tr_acc:.2%}**, "
        f"жаңа тестілік жиында — **{te_acc:.2%}** (айырмашылық: `{abs(tr_acc - te_acc):.2%}` — "
        f"{'артық үйрену (overfitting) байқалмайды, модель жаңа деректерге жақсы жалпыланады' if abs(tr_acc - te_acc) < 0.06 else 'оқыту мен тестілеу арасында айырмашылық бар'})."
    )
    st.write(
        f"* **Тест жиынындағы дұрыс болжамдар:** {total_correct} / {total_all} жазба "
        f"(дұрыс сау: **{tn}**, дұрыс диабет: **{tp}**)."
    )
    st.write(
        f"* **Қателіктер талдауы:** Жалған оң (`False Positive`) — **{fp}**, "
        f"жалған теріс (`False Negative`) — **{fn}** (диабеті бар пациентті өткізіп алмау үшін бақыланатын көрсеткіш)."
    )

with m_col2:
    st.markdown("#### Белгілердің маңыздылығы мен коэффициенттері")
    st.dataframe(coef_df, use_container_width=True, hide_index=True)

# --- БӨЛІМ 4: PANDAS ДЕРЕКТЕР ТАЛДАУЫ ЖӘНЕ ВИЗУАЛИЗАЦИЯ ---
st.divider()
st.subheader("4. Деректер жиынының талдауы (Pandas) және визуализациясы")

s1, s2, s3, s4 = st.columns(4)
s1.metric("Жалпы жазба", len(df))
s2.metric("Диабет бар (1)", int(df["Диабет"].sum()))
s3.metric("Диабет жоқ (0)", int((df["Диабет"] == 0).sum()))
s4.metric("Орташа глюкоза", f"{df['Глюкоза (мг/дл)'].mean():.1f} мг/дл")

st.dataframe(df.tail(20), use_container_width=True)

v1, v2 = st.columns(2)

with v1:
    st.markdown("#### Диабет бар (1) және жоқ (0) топтардың орташа көрсеткіштері")
    group_means = df.groupby("Диабет")[
        ["Глюкоза (мг/дл)", "BMI", "Қан қысымы (мм сын.бағ.)", "Жасы"]
    ].mean().round(1)
    group_means.index = ["Диабет жоқ (0)", "Диабет бар (1)"]
    st.bar_chart(group_means, height=300)

with v2:
    st.markdown("#### Симптомдардың кездесу саны (пациенттер саны)")
    symptom_cols = ["Полиурия", "Полидипсия", "Салмақ жоғалту", "Әлсіздік", "Көру бұлыңғырлығы"]
    symptom_counts = df[symptom_cols].sum().sort_values(ascending=False)
    st.bar_chart(symptom_counts, height=300)

v3, v4 = st.columns(2)

with v3:
    st.markdown("#### Глюкоза деңгейінің бөлінуі (интервалдар бойынша)")
    glu_bins = pd.cut(
        df["Глюкоза (мг/дл)"],
        bins=[50, 99, 125, 160, 200, 300],
        labels=["<100", "100–125", "126–160", "161–200", ">200"]
    )
    glu_dist = df.groupby(glu_bins, observed=False)["Диабет"].agg(
        Жалпы="count",
        Диабет_бар="sum"
    )
    st.bar_chart(glu_dist, height=300)

with v4:
    st.markdown("#### Жастық топтар бойынша диабет үлесі (%)")
    age_bins = pd.cut(
        df["Жасы"],
        bins=[17, 29, 39, 49, 59, 90],
        labels=["18–29", "30–39", "40–49", "50–59", "60+"]
    )
    age_rate = (df.groupby(age_bins, observed=False)["Диабет"].mean() * 100).round(1)
    age_rate.name = "Диабет үлесі (%)"
    st.bar_chart(age_rate, height=300)

st.warning(
    "⚠️ **Шектеулер және медициналық ескерту:** Бұл жүйе оқу-аналитикалық скрининг құралы болып табылады. "
    "Ол зертханалық талдауларды алмастырмайды және нақты диагноз қоймайды."
)