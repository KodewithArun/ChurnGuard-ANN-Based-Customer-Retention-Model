import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Page config
st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

# --- Dummy Model & Preprocessors ---
@st.cache_resource
def load_model(dummy=True):
    if dummy:
        class DummyModel:
            def predict(self, X, verbose=0):
                balance = X[0][4]
                is_active = X[0][7]
                return np.array([[0.85]]) if balance > 100000 and is_active == 0 else np.array([[0.15]])
        model = DummyModel()
        scaler = StandardScaler()
        encoder = OneHotEncoder()
        encoder.fit(pd.DataFrame({'Geography': ['France','Germany','Spain']}))
        scaler.fit(np.array([[0]*12]))
        return model, scaler, encoder

# --- Prediction function ---
def predict_churn(model, scaler, encoder, data):
    df = pd.DataFrame(data, index=[0])
    df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})
    geo_encoded = encoder.transform(df[['Geography']])
    geo_df = pd.DataFrame(geo_encoded.toarray(), columns=encoder.get_feature_names_out(['Geography']))
    df_final = pd.concat([df.drop('Geography', axis=1).reset_index(drop=True),
                          geo_df.reset_index(drop=True)], axis=1)
    features = ['CreditScore', 'Gender', 'Age', 'Tenure', 'Balance', 
                'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 
                'Geography_France', 'Geography_Germany', 'Geography_Spain']
    for feat in features:
        if feat not in df_final.columns:
            df_final[feat] = 0
    df_final = df_final[features]
    scaled_data = scaler.transform(df_final)
    probability = float(model.predict(scaled_data, verbose=0)[0][0])
    return probability

# --- Main App ---
st.title("💼 Customer Churn Prediction")

# Updated image URL with container width
st.image("https://www.optimove.com/wp-content/uploads/2022/12/Predicting-Churn.png", caption="Predicting Customer Churn",
         use_container_width=True)

model, scaler, encoder = load_model(dummy=True)

# --- Dummy data presets ---
dummy_data = {
    "High Risk": {'CreditScore':400,'Geography':"France",'Gender':"Male",'Age':50,'Tenure':2,'Balance':150000.0,'NumOfProducts':1,'HasCrCard':True,'IsActiveMember':False,'EstimatedSalary':50000.0},
    "Low Risk": {'CreditScore':700,'Geography':"Germany",'Gender':"Female",'Age':30,'Tenure':5,'Balance':20000.0,'NumOfProducts':2,'HasCrCard':True,'IsActiveMember':True,'EstimatedSalary':80000.0}
}

# Sidebar
with st.sidebar:
    st.header("Customer Information")
    scenario = st.selectbox("Select Scenario", ["Custom Input", "High Risk", "Low Risk"])

    # Update session_state based on scenario
    if scenario in dummy_data:
        for k, v in dummy_data[scenario].items():
            st.session_state[k] = v

    # Render inputs with session_state
    credit_score = st.number_input("Credit Score", 300, 850, value=st.session_state.get('CreditScore',650))
    geography = st.selectbox("Country", ["France", "Germany", "Spain"], index=["France","Germany","Spain"].index(st.session_state.get('Geography',"France")))
    gender = st.selectbox("Gender", ["Male", "Female"], index=["Male","Female"].index(st.session_state.get('Gender',"Male")))
    age = st.number_input("Age", 18, 100, value=st.session_state.get('Age',40))
    tenure = st.number_input("Tenure (Years)", 0, 10, value=st.session_state.get('Tenure',5))
    balance = st.number_input("Balance ($)", 0.0, 300000.0, value=st.session_state.get('Balance',50000.0))
    num_products = st.selectbox("Number of Products", [1,2,3,4], index=(st.session_state.get('NumOfProducts',2)-1))
    has_card = st.checkbox("Has Credit Card", value=st.session_state.get('HasCrCard',True))
    is_active = st.checkbox("Active Member", value=st.session_state.get('IsActiveMember',True))
    salary = st.number_input("Estimated Salary ($)", 0.0, 200000.0, value=st.session_state.get('EstimatedSalary',75000.0))

    predict_btn = st.button("Predict", type="primary")

# Prediction
if predict_btn:
    input_data = {
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': int(has_card),
        'IsActiveMember': int(is_active),
        'EstimatedSalary': salary
    }
    probability = predict_churn(model, scaler, encoder, input_data)

    if probability is not None:
        st.subheader("Prediction Result")
        if probability > 0.5:
            st.error("🚨 YES - Customer is likely to leave")
        else:
            st.success("✅ NO - Customer is likely to stay")
        st.write(f"Churn Probability: {probability:.1%}")
        st.progress(probability)
else:
    st.info("Enter customer information in the sidebar and click **Predict**")
