import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

from src.feature_engineering import create_features
from agents.risk_agent import RiskAgent
from agents.retention_agent import RetentionAgent
from agents.decision_agent import DecisionAgent


st.set_page_config(
    page_title="Telecom Churn AI",
    page_icon="📡",
    layout="wide"
)


@st.cache_resource
def load_model():

    model = joblib.load(
        "models/final_churn_model.pkl"
    )

    threshold = joblib.load(
        "models/final_threshold.pkl"
    )

    return model, threshold


model, threshold = load_model()


st.sidebar.title("📡 Telecom Churn AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Agentic AI Demo"
    ]
)


st.sidebar.divider()

st.sidebar.write(
    "**Final Model**"
)

st.sidebar.write(
    "Weighted Logistic Regression + Tuned XGBoost"
)

st.sidebar.write(
    "**Threshold:** 0.48"
)


if page == "Project Overview":

    st.title(
        "📡 Telecom Customer Churn Prediction"
    )

    st.subheader(
        "Explainable Ensemble Learning and Agentic AI "
        "for Customer Retention"
    )

    st.write(
        "This project predicts telecom customers who are "
        "likely to leave the company and provides actionable "
        "retention recommendations."
    )

    st.divider()


    st.header("1. Problem Statement")

    st.write(
        """
        Customer churn is a major problem in the telecom industry.
        Losing existing customers can reduce revenue and increase
        customer acquisition costs.

        The objective of this project is to identify customers who
        are likely to churn using their service usage, contract,
        tenure and billing information.

        The system also explains important churn factors and provides
        retention recommendations.
        """
    )


    st.divider()


    st.header("2. Dataset")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Customers",
            "7,043"
        )

    with col2:

        st.metric(
            "Original Features",
            "19"
        )

    with col3:

        st.metric(
            "Churn Rate",
            "26.54%"
        )


    st.write(
        """
        The dataset contains customer demographics,
        telecom services, contract information,
        payment methods, tenure and billing information.
        """
    )


    st.divider()


    st.header("3. Research Paper Baseline")

    st.info(
        "Research Base: Churn Prediction in "
        "Telecommunication Industry using Kernel "
        "Support Vector Machines"
    )

    st.write(
        """
        The research-paper-inspired approach focuses on:

        • RBF Kernel Support Vector Machine

        • Handling class imbalance

        • SMOTE-ENN

        • Feature selection / preprocessing

        The main idea is to improve detection of customers
        belonging to the minority churn class.
        """
    )


    st.subheader(
        "Our Paper-Inspired Implementation"
    )

    baseline1, baseline2, baseline3 = st.columns(3)

    with baseline1:

        st.metric(
            "RBF-SVM Recall",
            "49.77%"
        )

    with baseline2:

        st.metric(
            "SMOTE-ENN + SVM Recall",
            "82.94%",
            "+33.17%"
        )

    with baseline3:

        st.metric(
            "SMOTE-ENN F1",
            "61.00%"
        )


    st.success(
        "SMOTE-ENN substantially improved churn recall, "
        "but precision and overall balanced performance decreased."
    )


    st.divider()


    st.header("4. Proposed Improvements")

    st.write(
        """
        Instead of stopping with the research baseline,
        several improvements were experimentally evaluated.
        """
    )


    improvement1, improvement2 = st.columns(2)


    with improvement1:

        st.subheader("Feature Engineering")

        st.write(
            """
            • Tenure Group

            • Monthly Charge Group

            • Total Services

            • Average Monthly Charge
            """
        )


        st.subheader("Imbalance Handling")

        st.write(
            """
            • Class Weighting

            • SMOTE-ENN

            • Stratified Cross-Validation
            """
        )


    with improvement2:

        st.subheader("Advanced Modelling")

        st.write(
            """
            • XGBoost

            • RandomizedSearchCV

            • Hyperparameter Tuning

            • Threshold Optimization
            """
        )


        st.subheader("Hybrid Ensemble")

        st.write(
            """
            Weighted Logistic Regression

            +

            Tuned XGBoost

            →

            Soft Voting Ensemble
            """
        )


    st.divider()


    st.header("5. Model Development Pipeline")

    st.code(
        """
Dataset
   ↓
Data Cleaning
   ↓
EDA
   ↓
80/20 Stratified Split
   ↓
Preprocessing Pipeline
   ↓
Baseline Models
   ├── Logistic Regression
   ├── Decision Tree
   ├── Random Forest
   └── RBF-SVM
   ↓
Feature Engineering
   ↓
Class Weight Experiment
   ↓
SMOTE-ENN + RBF-SVM
   ↓
XGBoost
   ↓
Hyperparameter Tuning
   ↓
Weighted Logistic + Tuned XGBoost
   ↓
Soft Voting Ensemble
   ↓
Threshold Tuning
   ↓
Final Model
   ↓
SHAP Explainability
   ↓
Agentic AI
        """,
        language=None
    )


    st.divider()


    st.header("6. Model Comparison")

    results = pd.DataFrame({

        "Model": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "RBF-SVM",
            "Weighted Logistic",
            "Weighted Random Forest",
            "Weighted RBF-SVM",
            "SMOTE-ENN + RBF-SVM",
            "XGBoost",
            "Proposed Ensemble"
        ],

        "Accuracy": [
            0.8019,
            0.7302,
            0.7843,
            0.8035,
            0.7494,
            0.7785,
            0.7473,
            0.7189,
            0.8016,
            0.7909
        ],

        "Precision": [
            0.6526,
            0.4920,
            0.6220,
            0.6772,
            0.5181,
            0.5727,
            0.5158,
            0.4826,
            0.6595,
            0.5907
        ],

        "Recall": [
            0.5425,
            0.5057,
            0.4789,
            0.4977,
            0.8013,
            0.6495,
            0.7779,
            0.8294,
            0.5231,
            0.6890
        ],

        "F1": [
            0.5918,
            0.4986,
            0.5410,
            0.5735,
            0.6291,
            0.6085,
            0.6200,
            0.6100,
            0.5831,
            0.6360
        ],

        "ROC-AUC": [
            0.8460,
            0.6583,
            0.8182,
            0.7998,
            0.8459,
            0.8267,
            0.8283,
            0.8298,
            0.8465,
            0.8499
        ],

        "PR-AUC": [
            0.6613,
            0.3803,
            0.6102,
            0.6373,
            0.6592,
            0.6107,
            0.6106,
            0.6127,
            0.6650,
            0.6707
        ]
    })


    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )


    st.success(
        "The proposed ensemble achieved the best "
        "F1-score, ROC-AUC and PR-AUC during "
        "cross-validation."
    )


    st.divider()


    st.header("7. Research Baseline vs Proposed Model")


    comparison = pd.DataFrame({

        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
            "PR-AUC"
        ],

        "SMOTE-ENN + RBF-SVM": [
            0.7189,
            0.4826,
            0.8294,
            0.6100,
            0.8298,
            0.6127
        ],

        "Proposed Ensemble": [
            0.7909,
            0.5907,
            0.6890,
            0.6360,
            0.8499,
            0.6707
        ]
    })


    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )


    st.write(
        """
        The paper-inspired SMOTE-ENN + RBF-SVM model
        achieved the highest recall.

        However, the proposed ensemble achieved a better
        overall balance with higher Accuracy, Precision,
        F1, ROC-AUC and PR-AUC.
        """
    )


    st.divider()


    st.header("8. Final Unseen Test Results")


    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.metric(
            "Accuracy",
            "77.08%"
        )

        st.metric(
            "Precision",
            "55.28%"
        )


    with metric2:

        st.metric(
            "Recall",
            "71.39%"
        )

        st.metric(
            "F1 Score",
            "62.31%"
        )


    with metric3:

        st.metric(
            "ROC-AUC",
            "84.67%"
        )

        st.metric(
            "PR-AUC",
            "65.73%"
        )


    st.write(
        """
        Final evaluation was performed once on 1,409
        previously unseen customers after model selection
        and threshold tuning were completed.
        """
    )


    st.subheader("Confusion Matrix")

    st.code(
        """
                 Predicted
                 Stay   Churn

Actual Stay      819     216
Actual Churn     107     267
        """,
        language=None
    )


    if os.path.exists(
        "outputs/graphs/confusion_matrix.png"
    ):

        st.image(
            "outputs/graphs/confusion_matrix.png",
            width=600
        )


    st.divider()


    st.header("9. Explainable AI — SHAP")

    st.write(
        """
        SHAP was used to understand which customer
        characteristics have the strongest influence
        on the XGBoost component of the final ensemble.
        """
    )


    shap_features = pd.DataFrame({

        "Feature": [
            "Month-to-month Contract",
            "Tenure",
            "Fiber Optic Internet",
            "No Online Security",
            "No Tech Support",
            "Two Year Contract",
            "Electronic Check",
            "Monthly Charges",
            "Paperless Billing",
            "Total Charges"
        ],

        "Importance": [
            0.5249,
            0.4433,
            0.2852,
            0.2222,
            0.1803,
            0.1674,
            0.1620,
            0.1304,
            0.1250,
            0.1198
        ]
    })


    st.dataframe(
        shap_features,
        use_container_width=True,
        hide_index=True
    )


    if os.path.exists(
        "outputs/graphs/shap_bar.png"
    ):

        st.image(
            "outputs/graphs/shap_bar.png",
            caption="SHAP Global Feature Importance"
        )


    st.info(
        "The strongest model factors include contract type, "
        "tenure, internet service, security/support services, "
        "payment method and customer charges."
    )


    st.divider()


    st.header("10. Final Proposed System")

    st.success(
        """
        Weighted Logistic Regression
        +
        Tuned XGBoost
        +
        Soft Voting
        +
        Threshold Optimization
        +
        SHAP Explainability
        +
        Agentic AI Retention Decision System
        """
    )


    st.write(
        """
        The final system does not only predict churn.

        It estimates customer churn probability,
        identifies important risk factors and converts
        the prediction into actionable retention
        recommendations.
        """
    )


    st.info(
        "Open 'Agentic AI Demo' from the sidebar "
        "to test the system with a new customer."
    )



elif page == "Agentic AI Demo":

    st.title(
        "🤖 Agentic AI Customer Retention System"
    )

    st.write(
        "Enter customer information to predict churn "
        "and generate retention recommendations."
    )

    st.divider()


    st.subheader("Customer Information")


    col1, col2, col3 = st.columns(3)


    with col1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        senior_text = st.selectbox(
            "Senior Citizen",
            ["No", "Yes"]
        )

        SeniorCitizen = (
            1
            if senior_text == "Yes"
            else 0
        )

        Partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        Dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )


    with col2:

        PhoneService = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )


        if PhoneService == "Yes":

            MultipleLines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No"]
            )

        else:

            MultipleLines = (
                "No phone service"
            )


        InternetService = st.selectbox(
            "Internet Service",
            [
                "DSL",
                "Fiber optic",
                "No"
            ]
        )


        if InternetService == "No":

            OnlineSecurity = (
                "No internet service"
            )

            OnlineBackup = (
                "No internet service"
            )

            DeviceProtection = (
                "No internet service"
            )

        else:

            OnlineSecurity = st.selectbox(
                "Online Security",
                ["Yes", "No"]
            )

            OnlineBackup = st.selectbox(
                "Online Backup",
                ["Yes", "No"]
            )

            DeviceProtection = st.selectbox(
                "Device Protection",
                ["Yes", "No"]
            )


    with col3:

        if InternetService == "No":

            TechSupport = (
                "No internet service"
            )

            StreamingTV = (
                "No internet service"
            )

            StreamingMovies = (
                "No internet service"
            )

        else:

            TechSupport = st.selectbox(
                "Tech Support",
                ["Yes", "No"]
            )

            StreamingTV = st.selectbox(
                "Streaming TV",
                ["Yes", "No"]
            )

            StreamingMovies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No"]
            )


        Contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        PaperlessBilling = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )


    col4, col5, col6 = st.columns(3)


    with col4:

        PaymentMethod = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )


    with col5:

        MonthlyCharges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0,
            step=1.0
        )


    with col6:

        TotalCharges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=500.0,
            step=10.0
        )


    st.divider()


    analyze = st.button(
        "🔍 Analyze Customer",
        type="primary",
        use_container_width=True
    )


    if analyze:

        customer = {

            "gender": gender,

            "SeniorCitizen":
                SeniorCitizen,

            "Partner":
                Partner,

            "Dependents":
                Dependents,

            "tenure":
                tenure,

            "PhoneService":
                PhoneService,

            "MultipleLines":
                MultipleLines,

            "InternetService":
                InternetService,

            "OnlineSecurity":
                OnlineSecurity,

            "OnlineBackup":
                OnlineBackup,

            "DeviceProtection":
                DeviceProtection,

            "TechSupport":
                TechSupport,

            "StreamingTV":
                StreamingTV,

            "StreamingMovies":
                StreamingMovies,

            "Contract":
                Contract,

            "PaperlessBilling":
                PaperlessBilling,

            "PaymentMethod":
                PaymentMethod,

            "MonthlyCharges":
                MonthlyCharges,

            "TotalCharges":
                TotalCharges
        }


        customer_df = pd.DataFrame(
            [customer]
        )


        customer_processed = create_features(
            customer_df
        )


        probability = model.predict_proba(
            customer_processed
        )[0][1]


        prediction = int(
            probability >= threshold
        )


        risk_agent = RiskAgent()

        retention_agent = RetentionAgent()

        decision_agent = DecisionAgent()


        risk_result = risk_agent.analyze(
            probability,
            threshold
        )


        retention_result = (
            retention_agent.recommend(
                customer
            )
        )


        decision_result = (
            decision_agent.decide(
                risk_result,
                retention_result
            )
        )


        st.divider()


        st.header(
            "Customer Analysis"
        )


        result1, result2, result3 = (
            st.columns(3)
        )


        with result1:

            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )


        with result2:

            st.metric(
                "Risk Level",
                risk_result[
                    "risk_level"
                ]
            )


        with result3:

            st.metric(
                "Priority",
                risk_result[
                    "priority"
                ]
            )


        if prediction == 1:

            st.error(
                "⚠️ CUSTOMER LIKELY TO CHURN"
            )

        else:

            st.success(
                "✅ CUSTOMER LIKELY TO STAY"
            )


        left, right = st.columns(2)


        with left:

            st.subheader(
                "⚠️ Risk Factors"
            )

            for reason in retention_result[
                "reasons"
            ]:

                st.write(
                    "•",
                    reason
                )


        with right:

            st.subheader(
                "💡 Retention Recommendations"
            )

            for action in retention_result[
                "actions"
            ]:

                st.write(
                    "•",
                    action
                )


        st.divider()


        st.subheader(
            "🤖 Agentic AI Decision"
        )


        st.info(
            decision_result[
                "decision"
            ]
        )


        st.write(
            "**Action Priority:**",
            decision_result[
                "priority"
            ]
        )


        st.divider()


        st.subheader(
            "How the Decision Was Made"
        )


        st.code(
            f"""
Customer Information
        ↓
Final Ensemble Model
        ↓
Churn Probability = {probability * 100:.2f}%
        ↓
Risk Agent
        ↓
Risk Level = {risk_result["risk_level"]}
        ↓
Retention Agent
        ↓
Retention Strategies
        ↓
Decision Agent
        ↓
{decision_result["decision"]}
            """,
            language=None
        )


    st.divider()


    st.caption(
        "Final Model: Weighted Logistic Regression "
        "+ Tuned XGBoost Soft Voting Ensemble | "
        "Decision Threshold: 0.48"
    )