import os
import warnings
warnings.filterwarnings('ignore')

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.linear_model    import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (
    accuracy_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix, classification_report,
)

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Exam Pass/Fail Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
  html, body, [class*="css"] { font-family: 'Sora', sans-serif; }
  .stApp { background: #0d1117; color: #e6edf3; }

  section[data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #30363d; }
  section[data-testid="stSidebar"] * { color: #e6edf3 !important; }

  .card {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 12px; padding: 20px 24px; text-align: center;
  }
  .card .val {
    font-size: 1.9rem; font-weight: 700;
    font-family: 'JetBrains Mono', monospace; color: #58a6ff;
  }
  .card .lbl { font-size: 0.75rem; color: #8b949e; text-transform: uppercase; letter-spacing: .08em; margin-top: 4px; }

  .result-pass { background: linear-gradient(135deg,#0d3321,#145a32); border:1px solid #2ecc71; border-radius:16px; padding:32px; text-align:center; }
  .result-fail { background: linear-gradient(135deg,#3d0c0c,#641212); border:1px solid #e74c3c; border-radius:16px; padding:32px; text-align:center; }
  .r-emoji { font-size:3.5rem; }
  .r-label { font-size:2rem; font-weight:700; margin:8px 0 4px; }
  .r-sub   { font-size:.9rem; color:#8b949e; }

  .sec { font-size:.72rem; font-weight:600; letter-spacing:.12em; text-transform:uppercase;
         color:#58a6ff; margin:24px 0 12px; padding-bottom:6px; border-bottom:1px solid #21262d; }

  .bar-wrap { background:#21262d; border-radius:8px; overflow:hidden; height:10px; margin:6px 0; }
  .bar-pass { height:100%; background:linear-gradient(90deg,#2ecc71,#27ae60); border-radius:8px; }
  .bar-fail { height:100%; background:linear-gradient(90deg,#e74c3c,#c0392b); border-radius:8px; }

  .stSelectbox label, .stSlider label { color:#8b949e !important; font-size:.82rem !important; }
  h1,h2,h3 { color:#e6edf3; }
  .stTabs [data-baseweb="tab"]   { color:#8b949e; }
  .stTabs [aria-selected="true"] { color:#58a6ff !important; border-bottom-color:#58a6ff !important; }
  div[data-testid="stSlider"] > div { color:#e6edf3; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
DATA_PATH   = "cleaned_data.csv"   # sits next to app.py — no upload needed
MODEL_PATH  = "logistic_model.joblib"
SCALER_PATH = "scaler.joblib"
COLS_PATH   = "feature_cols.joblib"
BG          = '#0d1117'

ORDINAL = {
    'Parental_Involvement': {'Low':0,'Medium':1,'High':2},
    'Access_to_Resources':  {'Low':0,'Medium':1,'High':2},
    'Motivation_Level':     {'Low':0,'Medium':1,'High':2},
    'Attendance_Group':     {'<60%':0,'60-75%':1,'75-85%':2,'>85%':3},
}
BINARY = {
    'Extracurricular_Activities': {'No':0,'Yes':1},
    'Learning_Disabilities':      {'No':0,'Yes':1},
    'Gender':                     {'Female':0,'Male':1},
}

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def encode_student(raw: dict, feature_cols: list) -> pd.DataFrame:
    enc = raw.copy()
    for col, m in {**ORDINAL, **BINARY}.items():
        enc[col] = m[enc[col]]
    peer = enc.pop('Peer_Influence')
    enc['Peer_Influence_Neutral']  = 1 if peer == 'Neutral'  else 0
    enc['Peer_Influence_Positive'] = 1 if peer == 'Positive' else 0
    return pd.DataFrame([enc])[feature_cols]

def prep_dataframe(df: pd.DataFrame):
    df = df.copy()
    df['Target'] = (df['Exam_Score'] >= 65).astype(int)
    df.drop(columns=['Exam_Score','Pass_Fail','Pass_Fail_Label'], inplace=True)
    for col, m in {**ORDINAL, **BINARY}.items():
        df[col] = df[col].map(m)
    df = pd.get_dummies(df, columns=['Peer_Influence'], drop_first=True)
    X = df.drop(columns=['Target'])
    y = df['Target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    return X_train_sc, X_test_sc, y_train, y_test, X.columns.tolist(), scaler

# ─────────────────────────────────────────────
# Load from disk OR train once and save
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="🔧 Setting up model…")
def load_or_train():
    df_raw = pd.read_csv(DATA_PATH)
    X_train_sc, X_test_sc, y_train, y_test, feature_cols, scaler = prep_dataframe(df_raw)

    if all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, COLS_PATH]):
        # Load saved model — no retraining
        model        = joblib.load(MODEL_PATH)
        scaler       = joblib.load(SCALER_PATH)
        feature_cols = joblib.load(COLS_PATH)
    else:
        # First run: train and save
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train_sc, y_train)
        joblib.dump(model,        MODEL_PATH)
        joblib.dump(scaler,       SCALER_PATH)
        joblib.dump(feature_cols, COLS_PATH)

    preds  = model.predict(X_test_sc)
    probas = model.predict_proba(X_test_sc)[:, 1]
    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_sc  = cross_val_score(model, X_train_sc, y_train, cv=cv, scoring='accuracy')
    fpr, tpr, _ = roc_curve(y_test, probas)

    metrics = dict(
        acc     = accuracy_score(y_test, preds),
        f1      = f1_score(y_test, preds),
        auc     = roc_auc_score(y_test, probas),
        cv_mean = cv_sc.mean(),
        cv_std  = cv_sc.std(),
        cm      = confusion_matrix(y_test, preds),
        report  = classification_report(y_test, preds,
                      target_names=['Fail','Pass'], output_dict=True),
        fpr=fpr, tpr=tpr,
    )
    return model, scaler, feature_cols, metrics, df_raw

# ─────────────────────────────────────────────
# Guard: data file must exist
# ─────────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    st.error(f"❌ `{DATA_PATH}` not found. Place it in the same folder as `app.py`.")
    st.stop()

model, scaler, feature_cols, metrics, df_raw = load_or_train()

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Exam Predictor")
    st.markdown("---")
    loaded_from = "disk ✅" if all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, COLS_PATH]) else "fresh training 🔧"
    st.markdown(f"""
    <div style="font-size:.78rem;color:#8b949e;line-height:2.1;">
      <b style="color:#58a6ff;">Model:</b> Logistic Regression<br>
      <b style="color:#58a6ff;">Loaded from:</b> {loaded_from}<br>
      <b style="color:#58a6ff;">Dataset:</b> {len(df_raw):,} students<br>
      <b style="color:#58a6ff;">Target:</b> Pass if Score ≥ 65<br>
      <b style="color:#58a6ff;">Split:</b> 80 / 20<br>
      <b style="color:#58a6ff;">CV:</b> 5-Fold Stratified
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # Optional: replace dataset and retrain
    with st.expander("🔄 Replace dataset"):
        new_file = st.file_uploader("Upload new CSV", type="csv", key="replace")
        if new_file and st.button("Retrain with new data"):
            with open(DATA_PATH, "wb") as f:
                f.write(new_file.read())
            for p in [MODEL_PATH, SCALER_PATH, COLS_PATH]:
                if os.path.exists(p): os.remove(p)
            st.cache_resource.clear()
            st.rerun()

# ─────────────────────────────────────────────
# Header + KPI strip
# ─────────────────────────────────────────────
st.markdown("# 🎓 Exam Pass/Fail Predictor")
st.markdown('<p style="color:#8b949e;margin-top:-12px;">Logistic Regression · Pass threshold: score ≥ 65 · No upload needed</p>',
            unsafe_allow_html=True)
st.markdown("---")

k1,k2,k3,k4 = st.columns(4)
for col, val, lbl in [
    (k1, f"{metrics['acc']*100:.1f}%",  "Accuracy"),
    (k2, f"{metrics['f1']*100:.1f}%",   "F1 Score"),
    (k3, f"{metrics['auc']*100:.1f}%",  "ROC-AUC"),
    (k4, f"{metrics['cv_mean']*100:.1f}±{metrics['cv_std']*100:.1f}%", "CV Accuracy"),
]:
    col.markdown(f'<div class="card"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>',
                 unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮  Predict", "📊  Model Performance", "📈  Data Insights"])

# ══════════════════════════════════════════════
# TAB 1 — PREDICT
# ══════════════════════════════════════════════
with tab1:
    st.markdown("### Enter Student Details")
    st.markdown('<p style="color:#8b949e;font-size:.85rem;">Fill in the student profile then click Predict.</p>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown('<div class="sec">Academic</div>', unsafe_allow_html=True)
        hours       = st.slider("Hours Studied / week",      1,  44, 20)
        attendance  = st.slider("Attendance (%)",            60, 100, 85)
        prev_scores = st.slider("Previous Scores",           40, 100, 70)
        tutoring    = st.slider("Tutoring Sessions / month",  0,   8,  2)

    with c2:
        st.markdown('<div class="sec">Lifestyle</div>', unsafe_allow_html=True)
        sleep    = st.slider("Sleep Hours / night",          4, 10, 7)
        physical = st.slider("Physical Activity (hrs/week)", 0,  6, 3)
        extra    = st.selectbox("Extracurricular Activities", ['Yes','No'])
        stress   = st.slider("Stress Proxy", 0.07, 0.84, 0.45, step=0.01,
                             help="Composite score: 0 = low stress, 0.84 = high stress")

    with c3:
        st.markdown('<div class="sec">Environment</div>', unsafe_allow_html=True)
        parental   = st.selectbox("Parental Involvement",   ['Low','Medium','High'], index=2)
        resources  = st.selectbox("Access to Resources",    ['Low','Medium','High'], index=1)
        motivation = st.selectbox("Motivation Level",       ['Low','Medium','High'], index=2)
        peer       = st.selectbox("Peer Influence",         ['Positive','Neutral','Negative'])
        ld         = st.selectbox("Learning Disabilities",  ['No','Yes'])
        gender     = st.selectbox("Gender",                 ['Male','Female'])

    if   attendance <  60: att_grp = '<60%'
    elif attendance <  75: att_grp = '60-75%'
    elif attendance <  85: att_grp = '75-85%'
    else:                  att_grp = '>85%'

    st.markdown("---")
    if st.button("🔮 Predict", use_container_width=True, type="primary"):
        raw = dict(
            Hours_Studied=hours, Attendance=attendance,
            Parental_Involvement=parental, Access_to_Resources=resources,
            Extracurricular_Activities=extra, Sleep_Hours=sleep,
            Previous_Scores=prev_scores, Motivation_Level=motivation,
            Tutoring_Sessions=tutoring, Peer_Influence=peer,
            Physical_Activity=physical, Learning_Disabilities=ld,
            Gender=gender, Stress_Proxy=stress, Attendance_Group=att_grp,
        )
        try:
            inp    = scaler.transform(encode_student(raw, feature_cols))
            pred   = model.predict(inp)[0]
            proba  = model.predict_proba(inp)[0]
            pass_p = proba[1] * 100
            fail_p = proba[0] * 100

            r1, r2, r3 = st.columns([2,1,1])
            with r1:
                if pred == 1:
                    st.markdown('<div class="result-pass"><div class="r-emoji">✅</div>'
                                '<div class="r-label" style="color:#2ecc71;">PASS</div>'
                                '<div class="r-sub">Student is predicted to pass the exam</div></div>',
                                unsafe_allow_html=True)
                else:
                    st.markdown('<div class="result-fail"><div class="r-emoji">❌</div>'
                                '<div class="r-label" style="color:#e74c3c;">FAIL</div>'
                                '<div class="r-sub">Student is predicted to fail the exam</div></div>',
                                unsafe_allow_html=True)
            with r2:
                st.markdown(f'<div class="card"><div class="val" style="color:#2ecc71;">{pass_p:.1f}%</div>'
                            f'<div class="lbl">Pass Probability</div></div>', unsafe_allow_html=True)
            with r3:
                st.markdown(f'<div class="card"><div class="val" style="color:#e74c3c;">{fail_p:.1f}%</div>'
                            f'<div class="lbl">Fail Probability</div></div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""
            <div style="background:#161b22;border:1px solid #30363d;border-radius:12px;padding:20px;">
              <div style="font-size:.75rem;color:#8b949e;text-transform:uppercase;letter-spacing:.1em;margin-bottom:12px;">Confidence Breakdown</div>
              <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                <span style="font-size:.85rem;color:#2ecc71;">Pass</span>
                <span style="font-family:'JetBrains Mono',monospace;color:#2ecc71;">{pass_p:.1f}%</span>
              </div>
              <div class="bar-wrap"><div class="bar-pass" style="width:{pass_p}%"></div></div>
              <div style="display:flex;justify-content:space-between;margin:10px 0 4px;">
                <span style="font-size:.85rem;color:#e74c3c;">Fail</span>
                <span style="font-family:'JetBrains Mono',monospace;color:#e74c3c;">{fail_p:.1f}%</span>
              </div>
              <div class="bar-wrap"><div class="bar-fail" style="width:{fail_p}%"></div></div>
              <div style="margin-top:16px;font-size:.75rem;color:#8b949e;">
                Attendance group auto-detected: <b style="color:#58a6ff;">{att_grp}</b>
              </div>
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Prediction error: {e}")

# ══════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════
with tab2:
    st.markdown("### Logistic Regression — Performance Report")

    plt.rcParams.update({
        'text.color':'#e6edf3','axes.labelcolor':'#8b949e',
        'xtick.color':'#8b949e','ytick.color':'#8b949e',
    })
    fig, axes = plt.subplots(1, 3, figsize=(18,5), facecolor=BG)

    ax = axes[0]; ax.set_facecolor(BG)
    ax.plot(metrics['fpr'], metrics['tpr'], color='#58a6ff', lw=2.5,
            label=f"AUC = {metrics['auc']:.3f}")
    ax.fill_between(metrics['fpr'], metrics['tpr'], alpha=0.1, color='#58a6ff')
    ax.plot([0,1],[0,1], 'w--', lw=0.8, alpha=0.3)
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve', color='#e6edf3', fontweight='bold')
    ax.legend(fontsize=10, facecolor='#161b22', edgecolor='#30363d', labelcolor='#e6edf3')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')

    ax = axes[1]; ax.set_facecolor(BG)
    cm_pct = metrics['cm'].astype(float) / metrics['cm'].sum(axis=1, keepdims=True) * 100
    sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=['Fail','Pass'], yticklabels=['Fail','Pass'],
                ax=ax, cbar=False, linewidths=0.5,
                annot_kws={'color':'#e6edf3','fontsize':13})
    ax.set_title('Confusion Matrix (%)', color='#e6edf3', fontweight='bold')
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')

    ax = axes[2]; ax.set_facecolor(BG)
    coefs   = pd.Series(model.coef_[0], index=feature_cols).sort_values()
    col_map = ['#e74c3c' if v < 0 else '#2ecc71' for v in coefs.values]
    ax.barh(coefs.index, coefs.values, color=col_map, edgecolor='none')
    ax.axvline(0, color='#8b949e', lw=0.8, linestyle='--')
    ax.set_title('Feature Coefficients\n(green = ↑ Pass chance)', color='#e6edf3', fontweight='bold')
    ax.set_xlabel('Coefficient Value')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')

    fig.tight_layout(pad=2)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Classification Report")
    rdf = pd.DataFrame(metrics['report']).T.iloc[:2].round(3)
    rdf.index = ['Fail (0)','Pass (1)']
    st.dataframe(
        rdf[['precision','recall','f1-score','support']].style
          .format({'precision':'{:.3f}','recall':'{:.3f}','f1-score':'{:.3f}','support':'{:.0f}'})
          .background_gradient(cmap='Blues', subset=['precision','recall','f1-score']),
        use_container_width=True,
    )

    st.markdown("### 💾 Saved Model Files")
    ca, cb, cc = st.columns(3)
    for col, path, label in [
        (ca, MODEL_PATH,  "logistic_model.joblib"),
        (cb, SCALER_PATH, "scaler.joblib"),
        (cc, COLS_PATH,   "feature_cols.joblib"),
    ]:
        exists = os.path.exists(path)
        size   = f"{os.path.getsize(path)/1024:.1f} KB" if exists else "—"
        col.markdown(
            f'<div class="card"><div class="val" style="font-size:1.2rem;">{"✅" if exists else "❌"}</div>'
            f'<div style="font-family:JetBrains Mono,monospace;font-size:.72rem;color:#58a6ff;margin:6px 0;">{label}</div>'
            f'<div class="lbl">{size}</div></div>',
            unsafe_allow_html=True)

# ══════════════════════════════════════════════
# TAB 3 — DATA INSIGHTS
# ══════════════════════════════════════════════
with tab3:
    st.markdown("### Dataset Overview")

    d1,d2,d3,d4 = st.columns(4)
    for col, val, lbl in [
        (d1, f"{len(df_raw):,}",                           "Total Students"),
        (d2, f"{int((df_raw['Exam_Score']>=65).sum()):,}",  "Passing"),
        (d3, f"{int((df_raw['Exam_Score']< 65).sum()):,}",  "Failing"),
        (d4, f"{df_raw['Exam_Score'].mean():.1f}",          "Mean Score"),
    ]:
        col.markdown(f'<div class="card"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>',
                     unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    fig2, axes2 = plt.subplots(1, 3, figsize=(18,4.5), facecolor=BG)

    ax = axes2[0]; ax.set_facecolor(BG)
    ax.hist(df_raw['Exam_Score'], bins=30, color='#58a6ff', alpha=0.8, edgecolor='none')
    ax.axvline(65, color='#e74c3c', lw=2, linestyle='--', label='Pass threshold (65)')
    ax.set_xlabel('Exam Score'); ax.set_ylabel('Count')
    ax.set_title('Exam Score Distribution', color='#e6edf3', fontweight='bold')
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#e6edf3')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')

    ax = axes2[1]; ax.set_facecolor(BG)
    pm = df_raw['Exam_Score'] >= 65
    ax.scatter(df_raw.loc[~pm,'Hours_Studied'], df_raw.loc[~pm,'Exam_Score'],
               alpha=0.4, s=14, color='#e74c3c', label='Fail')
    ax.scatter(df_raw.loc[ pm,'Hours_Studied'], df_raw.loc[ pm,'Exam_Score'],
               alpha=0.4, s=14, color='#2ecc71', label='Pass')
    ax.axhline(65, color='#f0c040', lw=1.5, linestyle='--')
    ax.set_xlabel('Hours Studied'); ax.set_ylabel('Exam Score')
    ax.set_title('Hours Studied vs Exam Score', color='#e6edf3', fontweight='bold')
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#e6edf3')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')

    ax = axes2[2]; ax.set_facecolor(BG)
    grps  = ['<60%','60-75%','75-85%','>85%']
    rates = [df_raw.loc[df_raw['Attendance_Group']==g,'Exam_Score'].ge(65).mean()*100 for g in grps]
    bars  = ax.bar(grps, rates, color=['#e74c3c','#e67e22','#f0c040','#2ecc71'],
                   edgecolor='none', width=0.5)
    for b,v in zip(bars, rates):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+1,
                f'{v:.0f}%', ha='center', color='#e6edf3', fontsize=10)
    ax.set_ylim(0,115)
    ax.set_xlabel('Attendance Group'); ax.set_ylabel('Pass Rate (%)')
    ax.set_title('Pass Rate by Attendance Group', color='#e6edf3', fontweight='bold')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')

    fig2.tight_layout(pad=2)
    st.pyplot(fig2)
    plt.close(fig2)

    with st.expander("📄 Raw data sample (first 20 rows)"):
        st.dataframe(df_raw.head(20), use_container_width=True)
