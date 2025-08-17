from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Chargement du modèle
model = joblib.load('unemployment_model_clean_20250807_2023.joblib')

@app.route('/', methods=['GET', 'POST'])
def predict():
    prediction = None
    if request.method == 'POST':
        try:
            # Récupération des données du formulaire
            input_data = {
                'Region_encoded': int(request.form['region']),
                'Frequency_encoded': int(request.form['frequency']),
                ' Estimated Employed': float(request.form['employed']),
                ' Estimated Labour Participation Rate (%)': float(request.form['participation']),
                'longitude': float(request.form['longitude']),
                'latitude': float(request.form['latitude'])
            }
            
            # Création du DataFrame (attention aux espaces dans les noms de colonnes)
            df = pd.DataFrame([input_data], columns=[
                'Region_encoded', 
                'Frequency_encoded', 
                ' Estimated Employed', 
                ' Estimated Labour Participation Rate (%)',
                'longitude', 
                'latitude'
            ])
            
            # Prédiction
            prediction = round(model.predict(df)[0], 2)
            
        except Exception as e:
            prediction = f"Erreur: {str(e)}"
    
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)