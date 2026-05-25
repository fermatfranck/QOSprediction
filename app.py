"""
============================================================
SYSTÈME PRÉDICTIF DE LA QUALITÉ DE SERVICE VOIX (2G)
Côte d'Ivoire – Horizon 2026
Auteur : KOUASSI MOIYE FRANCK FERMAT
⚠️  DONNÉES SIMULÉES – USAGE ACADÉMIQUE UNIQUEMENT
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import json
from io import BytesIO

# ─── CONFIG PAGE ─────────────────────────────────────────
st.set_page_config(
    page_title="QoS Voix 2G – CI 2026",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── STYLE ───────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a3a5c 0%, #2e6da4 100%);
        color: white; padding: 20px 30px; border-radius: 10px;
        margin-bottom: 20px; text-align: center;
    }
    .metric-card {
        background: white; border-radius: 10px; padding: 15px 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.12); border-left: 5px solid #2e6da4;
        margin-bottom: 10px;
    }
    .status-good { background:#d4edda; color:#155724; padding:8px 16px;
        border-radius:20px; font-weight:bold; display:inline-block; }
    .status-avg  { background:#fff3cd; color:#856404; padding:8px 16px;
        border-radius:20px; font-weight:bold; display:inline-block; }
    .status-crit { background:#f8d7da; color:#721c24; padding:8px 16px;
        border-radius:20px; font-weight:bold; display:inline-block; }
    .disclaimer {
        background:#fff3cd; border:1px solid #ffc107; padding:10px 16px;
        border-radius:8px; font-size:0.85em; color:#856404; margin-bottom:15px;
    }
    .kpi-box {
        background: linear-gradient(135deg, #f8f9fa, #e9ecef);
        border-radius: 12px; padding: 18px; text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.08);
    }
    .kpi-value { font-size: 2.2em; font-weight: 800; color: #1a3a5c; }
    .kpi-label { font-size: 0.85em; color: #6c757d; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

# ─── HEADER ──────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h2>📡 Système Prédictif QoS Voix (2G) – Côte d'Ivoire 2026</h2>
    <p>Intelligence Artificielle & Télécommunications | Random Forest Regressor</p>
    <p style="font-size:0.85em; opacity:0.85;">Projet académique – KOUASSI MOIYE FRANCK FERMAT | Année 2025-2026</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer">
    ⚠️ <strong>DONNÉES CONFIDENTIELLES – SIMULATION :</strong> Les données utilisées dans cette application sont
    entièrement synthétiques et générées à des fins de démonstration académique. Elles ne représentent
    pas des données réelles d'opérateurs téléphoniques ou d'organismes de régulation.
</div>
""", unsafe_allow_html=True)

# ─── CHARGEMENT ──────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
    with open(os.path.join(BASE_DIR, "model_tci.pkl"), "rb") as f:
        rf_tci = pickle.load(f)
    with open(os.path.join(BASE_DIR, "model_tce.pkl"), "rb") as f:
        rf_tce = pickle.load(f)
    return rf_tci, rf_tce

@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE_DIR, "predictions_2026.csv"))
    df_hist = pd.read_csv(os.path.join(BASE_DIR, "dataset_historique_2020_2025.csv"))
    region_stats = pd.read_csv(os.path.join(BASE_DIR, "stats_regions.csv"))
    return df, df_hist, region_stats

@st.cache_data
def load_metrics():
    with open(os.path.join(BASE_DIR, "resultats_ml.json")) as f:
        return json.load(f)

rf_tci, rf_tce = load_models()
df, df_hist, region_stats = load_data()
results = load_metrics()

FEATURES = ["Pop_Est_2026","Nb_Sites_2G","Intentions_2026","Densite_Sites","Latitude","Longitude"]

def classify_zone(tci, tce):
    score = (tci + tce) / 2
    if score < 3.0:   return "Bonne qualité", "✅", "status-good"
    elif score < 6.0: return "Qualité moyenne", "⚠️", "status-avg"
    else:             return "Zone critique", "🚨", "status-crit"

# ─── SIDEBAR ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/f/fe/Flag_of_C%C3%B4te_d%27Ivoire.svg/320px-Flag_of_C%C3%B4te_d%27Ivoire.svg.png", width=120)
    st.markdown("### 🧭 Navigation")
    page = st.radio("", [
        "🏠 Tableau de bord",
        "🔍 Prédiction locale",
        "🗺️ Analyse régionale",
        "🤖 Performances du modèle",
        "📊 Données & Export"
    ])
    st.markdown("---")
    st.markdown("**📅 Horizon :** 2026")
    st.markdown("**🤖 Modèle :** Random Forest")
    st.markdown(f"**📍 Localités :** {len(df)}")
    st.markdown(f"**📚 Régions :** {df['Region'].nunique()}")
    st.markdown("---")
    st.caption("KOUASSI MOIYE FRANCK FERMAT")
    st.caption("Projet ML – Télécoms CI 2026")

# ═══════════════════════════════════════════════════════
# PAGE 1 : TABLEAU DE BORD
# ═══════════════════════════════════════════════════════
if page == "🏠 Tableau de bord":
    st.subheader("📊 Vue d'ensemble nationale – Prédictions 2026")
    
    bonne = (df["Statut_QoS"]=="Bonne qualité").sum()
    moyenne = (df["Statut_QoS"]=="Qualité moyenne").sum()
    critique = (df["Statut_QoS"]=="Zone critique").sum()
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="kpi-box"><div class="kpi-value">{len(df)}</div>
        <div class="kpi-label">Localités analysées</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="kpi-box"><div class="kpi-value" style="color:#155724">{bonne}</div>
        <div class="kpi-label">✅ Bonne qualité</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="kpi-box"><div class="kpi-value" style="color:#856404">{moyenne}</div>
        <div class="kpi-label">⚠️ Qualité moyenne</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="kpi-box"><div class="kpi-value" style="color:#721c24">{critique}</div>
        <div class="kpi-label">🚨 Zones critiques</div></div>""", unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Tci & Tce moyens par région")
        chart_data = region_stats[["Region","Tci_Moyen","Tce_Moyen"]].set_index("Region")
        st.bar_chart(chart_data, color=["#2e6da4","#e74c3c"])
    
    with col2:
        st.subheader("🏆 Top régions – Nb de sites 2G")
        top_sites = region_stats.sort_values("Sites_Total", ascending=False)
        st.bar_chart(top_sites.set_index("Region")["Sites_Total"], color="#27ae60")

    st.subheader("📋 Tableau récapitulatif par région")
    display_stats = region_stats.copy()
    display_stats.columns = ["Région","Localités","Tci Moy (%)","Tce Moy (%)","Sites 2G","Population 2026"]
    st.dataframe(display_stats.style.highlight_max(subset=["Tci Moy (%)","Tce Moy (%)"], color="#f8d7da")
                                   .highlight_min(subset=["Tci Moy (%)","Tce Moy (%)"], color="#d4edda"),
                 use_container_width=True)

    st.subheader("📉 Évolution historique nationale (2020-2025)")
    hist_nat = df_hist.groupby("Annee")[["Tci_Voix","Tce_Voix"]].mean().round(2)
    hist_nat.columns = ["Tci moyen (%)","Tce moyen (%)"]
    st.line_chart(hist_nat, color=["#2e6da4","#e74c3c"])
    st.caption("Source : Données simulées à des fins académiques. Les tendances reflètent un scénario de référence.")

# ═══════════════════════════════════════════════════════
# PAGE 2 : PRÉDICTION LOCALE
# ═══════════════════════════════════════════════════════
elif page == "🔍 Prédiction locale":
    st.subheader("🔍 Prédiction QoS par localité")
    
    tab1, tab2 = st.tabs(["📂 Localité existante", "➕ Nouvelle simulation"])
    
    with tab1:
        region_sel = st.selectbox("Sélectionner une région", sorted(df["Region"].unique()))
        locs = df[df["Region"]==region_sel]["Nom_Localite"].tolist()
        loc_sel = st.selectbox("Sélectionner une localité", locs)
        
        if st.button("🔎 Afficher les prédictions", key="btn_existing"):
            row = df[(df["Region"]==region_sel) & (df["Nom_Localite"]==loc_sel)].iloc[0]
            tci = row["Tci_Pred_2026"]
            tce = row["Tce_Pred_2026"]
            statut, icon, css = classify_zone(tci, tce)
            
            st.markdown("---")
            c1, c2, c3 = st.columns(3)
            c1.metric("📶 Tci (Taux de coupure)", f"{tci:.2f} %", delta=f"{tci - df['Tci_Pred_2026'].mean():.2f}% vs moy.")
            c2.metric("❌ Tce (Taux d'échec)", f"{tce:.2f} %", delta=f"{tce - df['Tce_Pred_2026'].mean():.2f}% vs moy.")
            c3.metric("👥 Population 2026", f"{int(row['Pop_Est_2026']):,}")
            
            st.markdown(f"""
            <div class="metric-card">
                <h4>📍 {loc_sel} — {region_sel}</h4>
                <p><strong>Statut QoS :</strong> <span class="{css}">{icon} {statut}</span></p>
                <p><strong>Sites 2G actifs :</strong> {int(row['Nb_Sites_2G'])}</p>
                <p><strong>Nouveaux sites planifiés :</strong> {int(row['Intentions_2026'])}</p>
                <p><strong>Densité sites/1000 hab :</strong> {row['Densite_Sites']:.4f}</p>
            </div>""", unsafe_allow_html=True)
            
            if statut == "Bonne qualité":
                st.success("✅ Cette localité présente une bonne qualité de service voix pour 2026. Maintien de la couverture recommandé.")
            elif statut == "Qualité moyenne":
                st.warning("⚠️ La qualité de service est acceptable mais nécessite un suivi. Envisager l'ajout d'un site supplémentaire.")
            else:
                st.error("🚨 ZONE CRITIQUE — Une intervention urgente est recommandée. Densité de sites insuffisante par rapport à la population.")
            
            st.subheader("📈 Historique de la région")
            hist_reg = df_hist[df_hist["Region"]==region_sel].groupby("Annee")[["Tci_Voix","Tce_Voix"]].mean().round(2)
            hist_reg.columns = ["Tci (%)","Tce (%)"]
            st.line_chart(hist_reg, color=["#2e6da4","#e74c3c"])
    
    with tab2:
        st.markdown("##### Simuler une localité personnalisée")
        c1, c2, c3 = st.columns(3)
        with c1:
            pop = st.number_input("Population estimée 2026", 1000, 6000000, 50000, step=1000)
            nb_sites = st.number_input("Nombre de sites 2G", 1, 500, 5)
        with c2:
            intentions = st.number_input("Nouveaux sites planifiés", 0, 10, 1)
            lat = st.number_input("Latitude", 4.0, 10.5, 6.5, format="%.4f")
        with c3:
            lon = st.number_input("Longitude", -8.5, -2.5, -5.5, format="%.4f")
        
        if st.button("🚀 Prédire la QoS", key="btn_new"):
            densite = nb_sites / (pop / 1000)
            X_new = pd.DataFrame([[pop, nb_sites, intentions, densite, lat, lon]], columns=FEATURES)
            tci_p = float(rf_tci.predict(X_new)[0])
            tce_p = float(rf_tce.predict(X_new)[0])
            statut, icon, css = classify_zone(tci_p, tce_p)
            
            c1, c2 = st.columns(2)
            c1.metric("📶 Tci prédit 2026", f"{tci_p:.2f} %")
            c2.metric("❌ Tce prédit 2026", f"{tce_p:.2f} %")
            st.markdown(f"""<div class="metric-card">
                <strong>Statut QoS prédit :</strong> <span class="{css}">{icon} {statut}</span><br>
                <strong>Densité calculée :</strong> {densite:.4f} sites/1000 hab
            </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# PAGE 3 : ANALYSE RÉGIONALE
# ═══════════════════════════════════════════════════════
elif page == "🗺️ Analyse régionale":
    st.subheader("🗺️ Analyse comparative par région")
    
    region_sel = st.selectbox("Choisir une région à détailler", sorted(df["Region"].unique()))
    df_reg = df[df["Region"]==region_sel].copy()
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📍 Localités", len(df_reg))
    c2.metric("📶 Tci moyen", f"{df_reg['Tci_Pred_2026'].mean():.2f}%")
    c3.metric("❌ Tce moyen", f"{df_reg['Tce_Pred_2026'].mean():.2f}%")
    c4.metric("🏗️ Sites 2G", int(df_reg["Nb_Sites_2G"].sum()))
    
    st.subheader(f"📋 Localités – {region_sel}")
    display = df_reg[["Nom_Localite","Pop_Est_2026","Nb_Sites_2G","Intentions_2026","Tci_Pred_2026","Tce_Pred_2026","Statut_QoS"]].copy()
    display.columns = ["Localité","Population","Sites 2G","Nvx sites 2026","Tci (%)","Tce (%)","Statut"]
    
    def color_statut(val):
        if val == "Bonne qualité": return "background-color: #d4edda"
        elif val == "Qualité moyenne": return "background-color: #fff3cd"
        else: return "background-color: #f8d7da"
    
    st.dataframe(display.style.map(color_statut, subset=["Statut"]), use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Tci par localité")
        chart_tci = df_reg.set_index("Nom_Localite")["Tci_Pred_2026"]
        st.bar_chart(chart_tci, color="#2e6da4")
    with col2:
        st.subheader("Tce par localité")
        chart_tce = df_reg.set_index("Nom_Localite")["Tce_Pred_2026"]
        st.bar_chart(chart_tce, color="#e74c3c")
    
    

# ═══════════════════════════════════════════════════════
# PAGE 4 : PERFORMANCES DU MODÈLE
# ═══════════════════════════════════════════════════════
elif page == "🤖 Performances du modèle":
    st.subheader("🤖 Évaluation du modèle Random Forest")
    
    m = results["metrics"]
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Modèle Tci (Taux de Coupure)")
        st.markdown(f"""
        <div class="metric-card">
            <p>📊 <strong>R² Score :</strong> {m['TCI']['R2']}</p>
            <p>📉 <strong>MAE :</strong> {m['TCI']['MAE']}</p>
            <p>📐 <strong>RMSE :</strong> {m['TCI']['RMSE']}</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("#### Modèle Tce (Taux d'Échec)")
        st.markdown(f"""
        <div class="metric-card">
            <p>📊 <strong>R² Score :</strong> {m['TCE']['R2']}</p>
            <p>📉 <strong>MAE :</strong> {m['TCE']['MAE']}</p>
            <p>📐 <strong>RMSE :</strong> {m['TCE']['RMSE']}</p>
        </div>""", unsafe_allow_html=True)
    
    st.markdown("---")
    st.subheader("🔑 Importance des variables (Tci)")
    fi_tci = pd.Series(results["feature_importance_tci"]).sort_values(ascending=True)
    fi_display = pd.DataFrame({"Feature": fi_tci.index, "Importance": fi_tci.values}).set_index("Feature")
    st.bar_chart(fi_display, color="#2e6da4")
    
    st.subheader("🔑 Importance des variables (Tce)")
    fi_tce = pd.Series(results["feature_importance_tce"]).sort_values(ascending=True)
    fi_tce_display = pd.DataFrame({"Feature": fi_tce.index, "Importance": fi_tce.values}).set_index("Feature")
    st.bar_chart(fi_tce_display, color="#e74c3c")
    
    st.markdown("---")
    st.subheader("📋 Paramètres du modèle")
    st.markdown("""
    | Paramètre | Valeur |
    |-----------|--------|
    | Algorithme | Random Forest Regressor |
    | n_estimators | 300 |
    | max_depth | 10 |
    | min_samples_leaf | 3 |
    | Données d'entraînement | 2020–2025 (80%) |
    | Données de test | 20% |
    | Variables cibles | Tci_Voix, Tce_Voix |
    """)

# ═══════════════════════════════════════════════════════
# PAGE 5 : DONNÉES & EXPORT
# ═══════════════════════════════════════════════════════
elif page == "📊 Données & Export":
    st.subheader("📊 Données et export")
    
    st.markdown("""
    <div class="disclaimer">
        ⚠️ <strong>RAPPEL :</strong> Ces données sont entièrement synthétiques. Générées uniquement
        pour la présentation du projet académique. Ne pas utiliser à des fins opérationnelles.
    </div>
    """, unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["📋 Prédictions 2026","📚 Historique 2020-2025","⬇️ Export"])
    
    with tab1:
        st.markdown(f"**{len(df)} localités — prédictions complètes**")
        filtre = st.multiselect("Filtrer par région", df["Region"].unique(), default=df["Region"].unique()[:3])
        df_filtré = df[df["Region"].isin(filtre)] if filtre else df
        cols = ["Nom_Localite","Region","Pop_Est_2026","Nb_Sites_2G","Intentions_2026","Densite_Sites","Tci_Pred_2026","Tce_Pred_2026","Statut_QoS"]
        st.dataframe(df_filtré[cols], use_container_width=True)
    
    with tab2:
        st.markdown(f"**{len(df_hist)} enregistrements historiques (2020–2025)**")
        yr = st.slider("Filtrer par année", 2020, 2025, (2020, 2025))
        df_h = df_hist[(df_hist["Annee"]>=yr[0]) & (df_hist["Annee"]<=yr[1])]
        st.dataframe(df_h[["Nom_Localite","Region","Annee","Nb_Sites_2G","Tci_Voix","Tce_Voix","Densite_Sites"]].head(200), use_container_width=True)
    
    with tab3:
        st.markdown("#### Télécharger les données")
        col1, col2 = st.columns(2)
        with col1:
            csv_pred = df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Prédictions 2026 (CSV)", csv_pred, "predictions_2026_CI.csv", "text/csv")
        with col2:
            csv_hist = df_hist.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Historique 2020-2025 (CSV)", csv_hist, "historique_qos_CI.csv", "text/csv")
        
        st.markdown("""
        **📌 Structure des données exportées :**
        - `Nom_Localite` : Dénomination de la localité
        - `Region` : Région administrative
        - `Pop_Est_2026` : Population estimée 2026
        - `Nb_Sites_2G` : Nombre de sites 2G actifs
        - `Intentions_2026` : Nouveaux sites planifiés
        - `Densite_Sites` : Sites / 1000 habitants
        - `Tci_Pred_2026` : Taux de coupure prédit (%)
        - `Tce_Pred_2026` : Taux d'échec prédit (%)
        - `Statut_QoS` : Classification automatique
        """)

# ─── FOOTER ──────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#6c757d; font-size:0.82em; padding: 10px;">
    📡 Système Prédictif QoS Voix 2G – Côte d'Ivoire | 
    <strong>KOUASSI MOIYE FRANCK FERMAT</strong> | Projet ML 2025-2026 |
    Données simulées – Usage académique uniquement
</div>
""", unsafe_allow_html=True)
