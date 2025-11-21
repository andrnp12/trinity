from flask import Flask, request, jsonify
import joblib
import sys

app = Flask(__name__)

# --- LOAD MODEL ---
try:
    # Pastikan file model.pkl ada di folder yang sama
    # Model ini diasumsikan adalah PIPELINE (Vectorizer + SVM)
    model = joblib.load('model_svm_sentimen.pkl')
    print("Model berhasil dimuat.", file=sys.stdout)
except Exception as e:
    print(f"Error memuat model: {e}", file=sys.stdout)
    model = None

@app.route('/')
def home():
    return "API Analisis Sentimen Aktif!"

@app.route('/predict', methods=['POST'])
def predict():
    # Cek apakah model sudah siap
    if not model:
        return jsonify({'error': 'Model tidak ditemukan atau gagal dimuat'}), 500

    try:
        # 1. Ambil data JSON dari PHP
        data = request.get_json()
        
        if 'text' not in data:
            return jsonify({'error': 'Tidak ada teks yang dikirim'}), 400
            
        text_input = data['text']
        
        # 2. Prediksi
        # Kita bungkus text_input dalam list [] karena model scikit-learn mengharapkan array/list
        # Contoh: model.predict(["Saya sangat senang hari ini"])
        prediction = model.predict([text_input])[0]
        
        # 3. Kirim hasil balik ke PHP
        return jsonify({
            'status': 'success',
            'text': text_input,
            'sentiment': str(prediction) # Positif/Negatif/Netral
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)