"""
中山医院血管外科 - 机器学习预测平台
主页 + 各模型子页面（5个特征：CdSA, γSA-pA, γSMA-aA, CpSA/CSMA, TI）
"""

import os
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ========== 模型路径 ==========
model_path = os.path.join(BASE_DIR, 'models', 'splenic_aneurysm_model_morphology.pkl')
scaler_path = os.path.join(BASE_DIR, 'models', 'splenic_aneurysm_scaler_morphology.pkl')
features_path = os.path.join(BASE_DIR, 'models', 'morphology_features.pkl')

site_model_path = os.path.join(BASE_DIR, 'models', 'site_prediction_model.pkl')
site_scaler_path = os.path.join(BASE_DIR, 'models', 'scaler_site.pkl')

# ========== 加载模型 ==========
MODEL_LOADED = False
SITE_MODEL_LOADED = False
feature_names = []

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_names = joblib.load(features_path)
    print(f"✓ 脾动脉瘤模型加载成功")
    print(f"  训练时的特征名: {feature_names}")
    MODEL_LOADED = True
except Exception as e:
    print(f"✗ 脾动脉瘤模型加载失败: {e}")

try:
    site_model = joblib.load(site_model_path)
    site_scaler = joblib.load(site_scaler_path)
    print(f"✓ 脾动脉瘤部位模型加载成功")
    SITE_MODEL_LOADED = True
except Exception as e:
    print(f"✗ 脾动脉瘤部位模型加载失败: {e}")
    site_model = None
    site_scaler = None

BEST_THRESHOLD = 0.5

SITE_MAP = {
    0: 'Proximal SA (近端脾动脉)',
    1: 'Distal SA (远端脾动脉)'
}

# ========== 预测函数 ==========
def predict_aneurysm(features_dict):
    if not MODEL_LOADED:
        return {'success': False, 'error': '模型未加载'}
    
    try:
        # 按训练时的特征顺序提取值
        feature_values = []
        for name in feature_names:
            if name not in features_dict:
                return {'success': False, 'error': f'缺少参数: {name}'}
            try:
                val = float(features_dict[name])
                if val < 0:
                    return {'success': False, 'error': f'参数 {name} 不能为负数'}
                feature_values.append(val)
            except ValueError:
                return {'success': False, 'error': f'参数 {name} 必须是数值'}
        
        # 构造 DataFrame，列名必须和训练时完全一致
        input_df = pd.DataFrame([feature_values], columns=feature_names)
        
        # 标准化
        input_scaled = scaler.transform(input_df)
        
        prob_aneurysm = model.predict_proba(input_scaled)[0][1]
        pred_aneurysm = 1 if prob_aneurysm >= BEST_THRESHOLD else 0
        confidence = prob_aneurysm if pred_aneurysm == 1 else 1 - prob_aneurysm
        
        result = {
            'success': True,
            'prediction': int(pred_aneurysm),
            'probability': float(prob_aneurysm),
            'confidence': float(confidence),
            'threshold': float(BEST_THRESHOLD),
            'site': None,
            'site_probability': None,
            'site_proba_all': None
        }
        
        if pred_aneurysm == 1 and SITE_MODEL_LOADED and site_model is not None:
            input_scaled_site = site_scaler.transform(input_df)
            site_pred = site_model.predict(input_scaled_site)[0]
            site_proba = site_model.predict_proba(input_scaled_site)[0]
            
            result['site'] = SITE_MAP.get(int(site_pred), 'Unknown')
            result['site_probability'] = float(max(site_proba))
            result['site_proba_all'] = {
                'Proximal SA': float(site_proba[0]) if len(site_proba) > 0 else 0,
                'Distal SA': float(site_proba[1]) if len(site_proba) > 1 else 0
            }
        
        return result
        
    except Exception as e:
        return {'success': False, 'error': str(e)}

# ========== 路由 ==========
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/splenic_aneurysm')
def splenic_aneurysm():
    return render_template('splenic_aneurysm.html', 
                          features=feature_names, 
                          threshold=BEST_THRESHOLD,
                          site_loaded=SITE_MODEL_LOADED)

@app.route('/predict_aneurysm', methods=['POST'])
def predict_aneurysm_api():
    data = request.get_json()
    if not data:
        return jsonify({'success': False, 'error': '请提供有效数据'})
    
    result = predict_aneurysm(data)
    return jsonify(result)

@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'models': {
            'splenic_aneurysm': MODEL_LOADED,
            'site': SITE_MODEL_LOADED
        },
        'features': feature_names
    })

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("中山医院血管外科 - 机器学习预测平台")
    print("=" * 60)
    print(f"训练时的特征名: {feature_names}")
    print(f"脾动脉瘤模型: {'✅ 已加载' if MODEL_LOADED else '❌ 未加载'}")
    print(f"脾动脉瘤部位模型: {'✅ 已加载' if SITE_MODEL_LOADED else '❌ 未加载'}")
    print(f"访问地址: http://127.0.0.1:5000")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)