from flask import Flask, render_template, request
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

app = Flask(__name__)

# ==============================
# Load or Train Model
# ==============================
try:
    model = joblib.load("thyroid_model.pkl")
    le_dict = joblib.load("label_encoder.pkl")  # dict of LabelEncoders per column
    scaler = joblib.load("scaler.pkl")
    print("✅ Model loaded successfully!")
except:
    print("⚙️ Training model for the first time...")
    df = pd.read_csv("thyroid_cancer.csv")
    df = df.dropna()

    le_dict = {}
    for col in df.columns:
        if df[col].dtype == 'object':
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            le_dict[col] = le

    X = df.drop('Recurred', axis=1)
    y = df['Recurred']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    joblib.dump(model, "thyroid_model.pkl")
    joblib.dump(le_dict, "label_encoder.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("✅ Model trained and saved!")

# ==============================
# Column mapping: form name -> CSV column
# ==============================
col_map = {
    'Hx_Smoking': 'Hx Smoking',
    'Hx_Radiotherapy': 'Hx Radiothreapy',
    'Physical_Examination': 'Physical Examination',
    'Thyroid_Function': 'Thyroid Function'
}

# ==============================
# Flask Routes
# ==============================
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    fields = ['Age','Gender','Smoking','Hx_Smoking','Hx_Radiotherapy',
              'Thyroid_Function','Physical_Examination','Adenopathy',
              'Pathology','Focality','Risk','T','N','M','Stage','Response']

    data = {}
    for field in fields:
        value = request.form.get(field)
        col_name = col_map.get(field, field)  # map underscore to CSV name
        if field == 'Age':
            data[col_name] = [int(value)]
        else:
            data[col_name] = [value]

    new_patient = pd.DataFrame(data)

    # Encode categorical features using saved LabelEncoders
    for col in new_patient.columns:
        if col in le_dict:
            le = le_dict[col]
            try:
                new_patient[col] = le.transform(new_patient[col])
            except ValueError:
                # If unseen label, assign -1
                new_patient[col] = -1

    # Scale input
    new_patient_scaled = scaler.transform(new_patient)

    # Predict
    prediction = model.predict(new_patient_scaled)
    result = "🔴 Cancer likely to Recur" if prediction[0] == 1 else "🟢 Cancer not likely to Recur"

    return render_template('index.html', prediction_text=result)

# ==============================
# Run Flask App
# ==============================
if __name__ == "__main__":
    app.run(debug=True)
