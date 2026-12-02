
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Employee Salary Prediction",
    page_icon="💼",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #172b46);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
div[data-testid="stMetric"] {
    background: #203b5c;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #38658c;
}
.stButton button {
    background: linear-gradient(90deg, #00c6ff, #0072ff);
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD FILES ----------------
@st.cache_data
def load_data():
    return pd.read_csv("employee_salary_dataset.csv")

df = load_data()
model = joblib.load("employee_salary_model.pkl")
model_columns = joblib.load("employee_salary_columns.pkl")

# ---------------- HEADER ----------------
st.title("💼 Employee Salary Prediction")
st.markdown("### Machine Learning Dashboard | Linear Regression")
st.caption("Explore employee salary trends and predict estimated monthly salary.")

st.divider()

# ---------------- KPI SECTION ----------------
c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Employees", f"{len(df):,}")
c2.metric("Average Salary", f"{df['Monthly_Salary'].mean():,.0f}")
c3.metric("Highest Salary", f"{df['Monthly_Salary'].max():,.0f}")
c4.metric("Average Experience", f"{df['Experience_Years'].mean():.1f} Years")

st.divider()

# ---------------- MODEL PERFORMANCE ----------------
st.divider()

st.header("🎯 Machine Learning Model Performance")

m1, m2, m3 = st.columns(3)

m1.metric("R² Score", "0.2178")
m2.metric("Mean Absolute Error (MAE)", "24,918.86")
m3.metric("Root Mean Squared Error (RMSE)", "30,368.18")

st.markdown("""
<div style="
    background: linear-gradient(135deg, #172554, #1e3a8a);
    padding: 18px;
    border-radius: 12px;
    border-left: 5px solid #60a5fa;
    color: white;
    margin-top: 15px;
">
    <h4 style="color: #93c5fd; margin-top: 0;">
        📊 Model Performance Insight
    </h4>
    <p style="font-size: 15px; line-height: 1.6;">
        The Linear Regression model explains approximately
        <b>21.78%</b> of the salary variation in the test dataset.
        The model provides experimental salary estimates.
        Its performance may improve with a larger and more diverse dataset.
    </p>
</div>
""", unsafe_allow_html=True)




# ---------------- SIDEBAR FILTERS ----------------
st.sidebar.title("📊 Dashboard Filters")

departments = st.sidebar.multiselect(
    "Select Department",
    sorted(df["Department"].dropna().unique()),
    default=sorted(df["Department"].dropna().unique())
)

filtered_df = df[df["Department"].isin(departments)]

# ---------------- GRAPHS ----------------
st.header("📈 Employee Salary Analytics")

col1, col2 = st.columns(2)

with col1:
    fig1 = px.histogram(
        filtered_df,
        x="Monthly_Salary",
        nbins=12,
        title="Salary Distribution",
        color_discrete_sequence=["#00C6FF"]
    )
    fig1.update_layout(template="plotly_dark")
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    dept_salary = filtered_df.groupby(
        "Department", as_index=False
    )["Monthly_Salary"].mean()

    fig2 = px.bar(
        dept_salary,
        x="Department",
        y="Monthly_Salary",
        color="Department",
        title="Average Salary by Department",
        text_auto=".2s"
    )
    fig2.update_layout(template="plotly_dark", showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

col3, col4 = st.columns(2)

with col3:
    fig3 = px.scatter(
        filtered_df,
        x="Experience_Years",
        y="Monthly_Salary",
        color="Education_Level",
        title="Experience vs Salary",
        size="Monthly_Salary"
    )
    fig3.update_layout(template="plotly_dark")
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    city_salary = filtered_df.groupby(
        "City", as_index=False
    )["Monthly_Salary"].mean()

    fig4 = px.pie(
        city_salary,
        names="City",
        values="Monthly_Salary",
        title="Average Salary Share by City",
        hole=0.4
    )
    fig4.update_layout(template="plotly_dark")
    st.plotly_chart(fig4, use_container_width=True)

st.divider()

# ---------------- SALARY PREDICTION ----------------
st.header("🤖 Predict Employee Salary")
st.write("Enter employee details below to estimate monthly salary.")

with st.form("salary_prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        experience = st.number_input(
            "Experience (Years)", min_value=0, max_value=50, value=5
        )
        age = st.number_input(
            "Age", min_value=18, max_value=70, value=30
        )

    with col2:
        department = st.selectbox(
            "Department", sorted(df["Department"].dropna().unique())
        )
        education = st.selectbox(
            "Education Level", sorted(df["Education_Level"].dropna().unique())
        )

    with col3:
        gender = st.selectbox(
            "Gender", sorted(df["Gender"].dropna().unique())
        )
        city = st.selectbox(
            "City", sorted(df["City"].dropna().unique())
        )

    predict_button = st.form_submit_button("✨ Predict Salary")

if predict_button:
    new_employee = pd.DataFrame([{
        "Experience_Years": experience,
        "Education_Level": education,
        "Age": age,
        "Gender": gender,
        "Department": department,
        "City": city
    }])

    new_employee = pd.get_dummies(
        new_employee, drop_first=True, dtype=int
    )

    new_employee = new_employee.reindex(
        columns=model_columns, fill_value=0
    )

    prediction = model.predict(new_employee)[0]

    st.success("Salary prediction completed!")
    st.metric("Estimated Monthly Salary", f"{prediction:,.2f}")

st.divider()

# ---------------- DATA TABLE ----------------
st.header("📋 Employee Dataset")
st.dataframe(filtered_df, use_container_width=True)

st.caption("Employee Salary Prediction | Developed using Python, Streamlit and Linear Regression")
