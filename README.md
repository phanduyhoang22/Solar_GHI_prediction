# Solar Radiation Prediction & Classification in Vietnam

### Multi-Horizon Forecasting (Weekly / Monthly / Quarterly) using Machine Learning with Explainable AI (SHAP)

---

## Project Overview
This project delivers an end-to-end Data Science workflow for **Global Horizontal Irradiance (GHI)** forecasting and classification across three representative macro-regions in Vietnam: **Hanoi** (North), **Da Nang** (Central), and **Ho Chi Minh City** (South). 

By leveraging nearly 10 years of historical meteorological data (2014–2023), the project targets parallel dual-tasks across multiple prediction horizons (**7-day, 30-day, and 90-day**):
1. **Regression Task:** Predicting continuous cumulative GHI values ($kWh/m^2/day$).
2. **Classification Task:** Categorizing solar energy potential into three customized operational levels: **Low**, **Moderate**, and **High**.

---

## Framework & System Architecture

```text
                       [ NASA POWER API V3 ]
                                 │
                                 ▼
                    [ 10-Year Historical Data ]
              (Hanoi · Da Nang · Ho Chi Minh City)
                                 │
                                 ▼
                     [ Feature Engineering ]
         ┌───────────────────────┴───────────────────────┐
         ▼                                               ▼
 [ Temporal & Cyclical ]                       [ Lag & Backward Rolling ]
(Sin/Cos, Dummy Seasons)                      (GHI_Lag1, GHI_Roll7/30)
         │                                               │
         └───────────────────────┬───────────────────────┘
                                 ▼
                     [ Multi-Horizon Targets ]
                   (Reverse Forward-Rolling)
                                 │
         ┌───────────────────────┴───────────────────────┐
         ▼                                               ▼
【 REGRESSION TASK 】                          【 CLASSIFICATION TASK 】
 ──► Random Forest Regressor                    ──► Random Forest Classifier (Main)
 ──► Support Vector Regressor (SVR)             ──► Support Vector Classifier (SVC)
 ──► K-Nearest Neighbors (KNN)                  ──► K-Nearest Neighbors (KNN)
         │                                               │
         ▼                                               ▼
 [ Metrics: RMSE, MAE, R² ]                     [ Metrics: Acc, F1-macro, CM ]
         │                                               │
         └───────────────────────┬───────────────────────┘
                                 ▼
                     [ Explainable AI (XAI) ]
                     ──► SHAP Global Summary
                     ──► SHAP Local Force Plot
