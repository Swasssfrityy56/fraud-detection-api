from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import os
from werkzeug.utils import secure_filename
from model import predict_fraud

app = Flask(__name__)
CORS(app)  # Enable CORS for Wix

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'csv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'message': 'Fraud Detection API is running',
        'endpoints': {
            '/health': 'Health check',
            '/api/detect': 'POST - Upload CSV for fraud detection'
        }
    }), 200

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'Backend is running'}), 200

@app.route('/api/detect', methods=['POST'])
def detect_fraud():
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Read CSV file
            df = pd.read_csv(filepath)
            
            # Process and predict
            results = predict_fraud(df)
            
            # Clean up uploaded file
            os.remove(filepath)
            
            return jsonify({
                'success': True,
                'total_transactions': len(results),
                'fraudulent_count': int(sum(results['is_fraud'])),
                'normal_count': int(len(results) - sum(results['is_fraud'])),
                'fraud_percentage': round((sum(results['is_fraud']) / len(results)) * 100, 2),
                'results': results.to_dict('records')[:100]  # Return first 100 for display
            }), 200
        
        return jsonify({'error': 'Invalid file type. Only CSV allowed'}), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
