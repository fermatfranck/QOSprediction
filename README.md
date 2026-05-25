<<<<<<< HEAD
# 📡 Système Prédictif QoS Voix 2G – Côte d'Ivoire 2026

**Auteur :** KOUASSI MOIYE FRANCK FERMAT  
**Année :** 2025–2026  
**Technologie :** Machine Learning – Random Forest Regressor

---

## ⚠️ AVERTISSEMENT IMPORTANT

> **Les données contenues dans ce projet sont ENTIÈREMENT SYNTHÉTIQUES.**  
> Elles ont été générées algorithmiquement à des fins de démonstration académique  
> et ne représentent PAS des données réelles d'opérateurs ou de régulateurs téléphoniques.  
> Usage strictement académique et pédagogique.

---

## 📁 Structure du projet

```
projet_qos/
├── app.py                          # Application Streamlit principale
├── requirements.txt                # Dépendances Python
├── README.md                       # Ce fichier
├── model_tci.pkl                   # Modèle RF pour Tci (Taux de coupure)
├── model_tce.pkl                   # Modèle RF pour Tce (Taux d'échec)
├── dataset_localites_2026.csv      # Dataset principal (90 localités)
├── dataset_historique_2020_2025.csv # Données historiques (540 enregistrements)
├── predictions_2026.csv            # Prédictions pour toutes les localités
├── stats_regions.csv               # Statistiques agrégées par région
└── resultats_ml.json               # Métriques et résultats du modèle
```

---

## 🚀 Installation et lancement

### 1. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 2. Lancer l'application Streamlit
```bash
cd projet_qos
streamlit run app.py
```

L'application s'ouvre automatiquement sur `http://localhost:8501`

---

## 🤖 Modèle Machine Learning

| Paramètre | Valeur |
|-----------|--------|
| Algorithme | Random Forest Regressor |
| n_estimators | 300 |
| max_depth | 10 |
| min_samples_leaf | 3 |
| Période d'entraînement | 2020–2025 |
| Split train/test | 80% / 20% |
| Variables cibles | Tci_Voix, Tce_Voix |
| R² Tci | 0.62 |
| R² Tce | 0.67 |

---

## 📊 Variables du dataset

| Variable | Description |
|----------|-------------|
| `Nom_Localite` | Dénomination officielle |
| `Region` | Région administrative |
| `Latitude` / `Longitude` | Coordonnées GPS |
| `Pop_Est_2026` | Population estimée 2026 |
| `Nb_Sites_2G` | Sites 2G actifs |
| `Intentions_2026` | Nouveaux sites planifiés |
| `Tci_Voix` | Taux de coupure (indicateur QoS) |
| `Tce_Voix` | Taux d'échec (indicateur QoS) |
| `Densite_Sites` | Nb_Sites_2G / Pop * 1000 |

---

## 🏷️ Classification des zones

| Statut | Condition | Interprétation |
|--------|-----------|----------------|
| ✅ Bonne qualité | Score < 3.0 | QoS satisfaisante |
| ⚠️ Qualité moyenne | 3.0 ≤ Score < 6.0 | Surveillance nécessaire |
| 🚨 Zone critique | Score ≥ 6.0 | Intervention urgente requise |

> Score = (Tci + Tce) / 2

---

## 🔄 Pour régénérer les données et le modèle
```bash
python generate_data_and_model.py
```

---

*Projet académique – Intelligence Artificielle & Télécommunications | 2025-2026*
=======
# QOSprediction
>>>>>>> f57ce4b233ab38e37aab237df61426d5b3ae6c93
"# predictionqos" 
