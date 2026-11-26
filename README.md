# Titanic Passenger Survival & Demographic Risk Analysis

## Project Overview
An end-to-end Data Analysis project built using **Python, Pandas, NumPy, Matplotlib, and Seaborn** to uncover passenger survival patterns and build a predictive classification model.

## Key Steps & Methodology
1. **Data Quality Audit & Cleaning:** Identified and resolved missing values in `Age`, `Fare`, and `Embarked` using median and mode imputation.
2. **Feature Engineering:** Created custom business features including `FamilySize` and a Python-based `AgeGroup` segmentation (`Child`, `Teenager`, `Adult`, `Senior`).
3. **KPI Summary Reporting:** Generated an automated CSV breakdown (`business_summary_report.csv`) analyzing survival rates across ticket classes and genders.
4. **Predictive Modeling:** Trained a Random Forest Classifier (`scikit-learn`) achieving ~78% baseline accuracy.

## Key Business Insights
* **Gender & Class Priority:** 1st-class female passengers had a **96.8%** survival rate, compared to **13.5%** for 3rd-class male passengers.
* **Age Segmentation:** Children (`Age < 13`) had significantly higher survival priority than adults and seniors.

## Visualizations
### Survival Rate by Ticket Class & Gender
![Class and Gender Survival](chart1_class_gender.png)

### Survival Rate by Custom Age Group
![Age Group Survival](chart2_age_groups.png)
