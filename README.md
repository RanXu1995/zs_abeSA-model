# zs_abeSA model

A machine learning-based web application for predicting aberrant splenic artery aneurysm risk and location using morphological parameters derived from CTA.

## 📖 Overview

This project implements a two‑stage prediction system for aberrant splenic artery aneurysms:

- **Stage I**: Predicts aneurysm occurrence using a K‑Nearest Neighbors (KNN) classifier
- **Stage II**: Predicts aneurysm location (proximal vs. distal SA) using a Random Forest classifier

The system is deployed as a Flask web application with bilingual (English/Chinese) support.

📁 Project Structure
splenic_aneurysm_app/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── training/
│   ├── train_model.py
│   └── config.py
├── webapp/
│   ├── app.py
│   ├── models/
│   ├── static/
│   └── templates/
└── docs/
    └── figures