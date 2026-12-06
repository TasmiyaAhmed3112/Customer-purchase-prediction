import streamlit as st
import pandas as pd
import joblib

model = joblib.load("Models/gradient_boosting_tuned.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

num_cols = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay"
]

df = pd.read_csv("data/online_shoppers_intention.csv")
df = df.drop_duplicates()

st.title("Online Shoppers Purchase Prediction")

st.header("Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Visitors", len(df))

purchase_rate = df["Revenue"].mean() * 100
col2.metric("Purchase Rate", f"{purchase_rate:.2f}%")

non_purchase_rate = 100 - purchase_rate
col3.metric("Non-Purchase Rate", f"{non_purchase_rate:.2f}%")

col4.metric("Model ROC-AUC", "93.65%")

st.write("Predict whether a website visitor is likely to make a purchase.")

st.header("Purchase Distribution")

revenue_counts = df["Revenue"].value_counts()
revenue_counts.index = ["No Purchase" if x == False else "Purchase" for x in revenue_counts.index]

st.bar_chart(revenue_counts)

st.header("Customer Information")

st.write("Enter visitor information to predict whether the visitor is likely to make a purchase.")
col1, col2 = st.columns(2)

with col1:
    administrative = st.number_input(
        "Administrative Pages",
        min_value=0,
        value=0
    )

    administrative_duration = st.number_input(
        "Administrative Duration",
        min_value=0.0,
        value=0.0
    )

    informational = st.number_input(
        "Informational Pages",
        min_value=0,
        value=0
    )

    informational_duration = st.number_input(
        "Informational Duration",
        min_value=0.0,
        value=0.0
    )

    product_related = st.number_input(
        "Product Related Pages",
        min_value=0,
        value=0
    )

with col2:
    product_related_duration = st.number_input(
        "Product Related Duration",
        min_value=0.0,
        value=0.0
    )

    bounce_rates = st.number_input(
        "Bounce Rate",
        min_value=0.0,
        value=0.0
    )

    exit_rates = st.number_input(
        "Exit Rate",
        min_value=0.0,
        value=0.0
    )

    page_values = st.number_input(
        "Page Value",
        min_value=0.0,
        value=0.0
    )

    special_day = st.number_input(
        "Special Day",
        min_value=0.0,
        max_value=1.0,
        value=0.0
    )

    #categorical inputs
    

col1, col2 = st.columns(2)

with col1:
    month = st.selectbox(
        "Month",
        df["Month"].unique()
    )

    visitor_type = st.selectbox(
        "Visitor Type",
        df["VisitorType"].unique()
    )

    operating_system = st.selectbox(
        "Operating System",
        sorted(df["OperatingSystems"].unique())
    )

    browser = st.selectbox(
        "Browser",
        sorted(df["Browser"].unique())
    )

with col2:
    region = st.selectbox(
        "Region",
        sorted(df["Region"].unique())
    )

    traffic_type = st.selectbox(
        "Traffic Type",
        sorted(df["TrafficType"].unique())
    )

    weekend = st.selectbox(
        "Weekend",
        [False, True]
    )


st.header("Prediction")

if st.button("Predict Purchase"):

    input_data = pd.DataFrame([{
        "Administrative": administrative,
        "Administrative_Duration": administrative_duration,
        "Informational": informational,
        "Informational_Duration": informational_duration,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_related_duration,
        "BounceRates": bounce_rates,
        "ExitRates": exit_rates,
        "PageValues": page_values,
        "SpecialDay": special_day,
        "Month": month,
        "OperatingSystems": operating_system,
        "Browser": browser,
        "Region": region,
        "TrafficType": traffic_type,
        "VisitorType": visitor_type,
        "Weekend": weekend
    }])
    input_data["Weekend"] = input_data["Weekend"].astype(int)

    input_data = pd.get_dummies(
        input_data,
        columns=[
            "VisitorType",
            "Month",
            "OperatingSystems",
            "Browser",
            "Region",
            "TrafficType"
        ],
        dtype=int
    )
    input_data = input_data.reindex(
    columns=feature_columns,
    fill_value=0
    )

    input_data[num_cols] = scaler.transform(input_data[num_cols])

    prediction = model.predict(input_data)[0]             #predict the class
    probabilities = model.predict_proba(input_data)[0]    #get the probabilities for each class
    true_class_index = list(model.classes_).index(True)   # Extract the probability corresponding to True (purchase)
    probability = probabilities[true_class_index]
    st.subheader("Prediction Result")

    if prediction:
        st.success("Prediction: Purchase")
    else:
        st.info("Prediction: No Purchase")

    st.write(f"Purchase Probability: {probability * 100:.2f}%")
        