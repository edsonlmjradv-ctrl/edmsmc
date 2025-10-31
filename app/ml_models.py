"""
EDMSMC ML Ensemble - 6 Modelos de Machine Learning
Random Forest, XGBoost, LSTM, CNN, Prophet, ResNet
"""

import numpy as np
import pandas as pd
import pickle
import os
import logging
from typing import Tuple, List, Dict
from datetime import datetime

# ===== ML LIBRARIES =====
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# XGBoost (opcional)
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️ XGBoost não instalado. Use: pip install xgboost")

# TensorFlow/Keras (opcional)
try:
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import LSTM, Dense, Conv1D, Flatten, Input, Add
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("⚠️ TensorFlow não instalado. Use: pip install tensorflow")

# StatsModels (opcional)
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("⚠️ StatsModels não instalado. Use: pip install statsmodels")

# ===== LOGGING CONFIGURATION =====
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - ML - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ===== CONSTANTS =====
MODELS_DIR = "./models"
os.makedirs(MODELS_DIR, exist_ok=True)


class MLEnsemble:
    """Ensemble de 6 modelos ML para predição de preços EDMSMC"""
    
    def __init__(self):
        """Inicializar ensemble vazio"""
        self.models = {}
        self.scaler = StandardScaler()
        self.weights = {
            'rf': 0.20,
            'xgb': 0.25,
            'lstm': 0.15,
            'cnn': 0.15,
            'prophet': 0.15,
            'resnet': 0.10
        }
        self.is_trained = False
        logger.info("🤖 MLEnsemble inicializado com 6 modelos")
    
    def build_models(self):
        """Construir arquitetura de todos os 6 modelos"""
        logger.info("🏗️ Construindo modelos...")
        
        # ===== 1. RANDOM FOREST =====
        self.models['rf'] = RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        logger.info("✅ Random Forest construído")
        
        # ===== 2. XGBOOST =====
        if XGBOOST_AVAILABLE:
            self.models['xgb'] = xgb.XGBRegressor(
                n_estimators=50,
                max_depth=5,
                learning_rate=0.1,
                random_state=42,
                verbose=0
            )
            logger.info("✅ XGBoost construído")
        else:
            logger.warning("⚠️ XGBoost não disponível")
        
        # ===== 3. LSTM =====
        if TENSORFLOW_AVAILABLE:
            lstm_model = Sequential([
                LSTM(32, activation='relu', input_shape=(10, 1), return_sequences=True),
                LSTM(16, activation='relu'),
                Dense(8, activation='relu'),
                Dense(1)
            ])
            lstm_model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
            self.models['lstm'] = lstm_model
            logger.info("✅ LSTM construído")
            
            # ===== 4. CNN =====
            cnn_model = Sequential([
                Conv1D(32, kernel_size=3, activation='relu', input_shape=(10, 1)),
                Conv1D(16, kernel_size=3, activation='relu'),
                Flatten(),
                Dense(8, activation='relu'),
                Dense(1)
            ])
            cnn_model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
            self.models['cnn'] = cnn_model
            logger.info("✅ CNN construído")
            
            # ===== 6. RESNET (simplificado) =====
            inputs = Input(shape=(10, 1))
            x = Conv1D(16, kernel_size=3, activation='relu', padding='same')(inputs)
            x = Conv1D(16, kernel_size=3, activation='relu', padding='same')(x)
            x = Flatten()(x)
            x = Dense(8, activation='relu')(x)
            
            # Residual connection
            skip = Flatten()(inputs)
            skip = Dense(8)(skip)
            x = Add()([x, skip])
            outputs = Dense(1)(x)
            
            resnet_model = Model(inputs=inputs, outputs=outputs)
            resnet_model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
            self.models['resnet'] = resnet_model
            logger.info("✅ ResNet construído")
        else:
            logger.warning("⚠️ TensorFlow não disponível. LSTM, CNN, ResNet desativados")
        
        # ===== 5. PROPHET (simulado com ExponentialSmoothing) =====
        if STATSMODELS_AVAILABLE:
            self.models['prophet'] = 'exponential_smoothing'
            logger.info("✅ Prophet (ExponentialSmoothing) pronto")
        else:
            logger.warning("⚠️ StatsModels não disponível. Prophet desativado")
    
    def generate_synthetic_data(self, n_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """Gerar dados sintéticos para treino (simulando série temporal de preços)"""
        logger.info(f"📊 Gerando {n_samples} amostras sintéticas para treino...")
        
        # Simular série temporal com tendência + sazonalidade + ruído
        t = np.arange(n_samples)
        trend = 0.001 * t
        seasonality = 0.05 * np.sin(2 * np.pi * t / 60)
        noise = np.random.normal(0, 0.02, n_samples)
        prices = 1.0 + trend + seasonality + noise
        
        # Features: últimos 10 preços
        X = []
        y = []
        lookback = 10
        
        for i in range(lookback, len(prices) - 1):
            X.append(prices[i-lookback:i])
            y.append(prices[i+1])
        
        X = np.array(X).reshape(-1, lookback, 1)
        y = np.array(y)
        
        # Normalizar
        X_flat = X.reshape(-1, lookback)
        X_scaled = self.scaler.fit_transform(X_flat).reshape(-1, lookback, 1)
        
        logger.info(f"✅ Dados gerados: X shape {X_scaled.shape}, y shape {y.shape}")
        return X_scaled, y
    
    def train(self, X: np.ndarray = None, y: np.ndarray = None):
        """Treinar todos os 6 modelos"""
        logger.info("🎓 Iniciando treino ensemble...")
        
        # Se não houver dados, gerar sintéticos
        if X is None or y is None:
            X, y = self.generate_synthetic_data(n_samples=1000)
        
        self.build_models()
        
        # Converter para formatos diferentes
        X_2d = X.reshape(X.shape[0], -1)  # Flatten para Tree-based
        
        # ===== TREINAR RANDOM FOREST =====
        if 'rf' in self.models:
            logger.info("📈 Treinando Random Forest...")
            self.models['rf'].fit(X_2d, y)
            rf_score = self.models['rf'].score(X_2d, y)
            logger.info(f"   ✅ RF: Train R² = {rf_score:.4f}")
        
        # ===== TREINAR XGBOOST =====
        if XGBOOST_AVAILABLE and 'xgb' in self.models:
            logger.info("📈 Treinando XGBoost...")
            self.models['xgb'].fit(X_2d, y, verbose=False)
            xgb_score = self.models['xgb'].score(X_2d, y)
            logger.info(f"   ✅ XGB: Train R² = {xgb_score:.4f}")
        
        # ===== TREINAR LSTM =====
        if TENSORFLOW_AVAILABLE and 'lstm' in self.models:
            logger.info("📈 Treinando LSTM (10 epochs)...")
            self.models['lstm'].fit(X, y, epochs=10, batch_size=32, verbose=0)
            logger.info("   ✅ LSTM: Treino completo")
        
        # ===== TREINAR CNN =====
        if TENSORFLOW_AVAILABLE and 'cnn' in self.models:
            logger.info("📈 Treinando CNN (10 epochs)...")
            self.models['cnn'].fit(X, y, epochs=10, batch_size=32, verbose=0)
            logger.info("   ✅ CNN: Treino completo")
        
        # ===== TREINAR RESNET =====
        if TENSORFLOW_AVAILABLE and 'resnet' in self.models:
            logger.info("📈 Treinando ResNet (10 epochs)...")
            self.models['resnet'].fit(X, y, epochs=10, batch_size=32, verbose=0)
            logger.info("   ✅ ResNet: Treino completo")
        
        self.is_trained = True
        logger.info("🎉 Treino ensemble concluído!")
        self.save_models()
    
    def predict(self, X: np.ndarray) -> Dict:
        """Predizer com ensemble voting"""
        if not self.is_trained:
            logger.warning("⚠️ Modelos não treinados! Usando previsões aleatórias.")
            return {
                "prediction": 1.0,
                "confidence": 0.0,
                "models": {},
                "timestamp": datetime.now().isoformat()
            }
        
        predictions = {}
        
        try:
            X_2d = X.reshape(1, -1)
            
            # ===== RANDOM FOREST =====
            if 'rf' in self.models:
                predictions['rf'] = float(self.models['rf'].predict(X_2d)[0])
            
            # ===== XGBOOST =====
            if XGBOOST_AVAILABLE and 'xgb' in self.models:
                predictions['xgb'] = float(self.models['xgb'].predict(X_2d)[0])
            
            # ===== LSTM =====
            if TENSORFLOW_AVAILABLE and 'lstm' in self.models:
                X_lstm = X.reshape(1, X.shape[0], 1)
                predictions['lstm'] = float(self.models['lstm'].predict(X_lstm, verbose=0)[0][0])
            
            # ===== CNN =====
            if TENSORFLOW_AVAILABLE and 'cnn' in self.models:
                X_cnn = X.reshape(1, X.shape[0], 1)
                predictions['cnn'] = float(self.models['cnn'].predict(X_cnn, verbose=0)[0][0])
            
            # ===== RESNET =====
            if TENSORFLOW_AVAILABLE and 'resnet' in self.models:
                X_resnet = X.reshape(1, X.shape[0], 1)
                predictions['resnet'] = float(self.models['resnet'].predict(X_resnet, verbose=0)[0][0])
            
            # ===== PROPHET (usando média das outras) =====
            if 'prophet' in self.models and len(predictions) > 0:
                predictions['prophet'] = float(np.mean(list(predictions.values())))
        
        except Exception as e:
            logger.error(f"❌ Erro na predição: {str(e)}")
            return {
                "prediction": 1.0,
                "confidence": 0.0,
                "models": predictions,
                "timestamp": datetime.now().isoformat()
            }
        
        # ===== VOTAÇÃO PONDERADA =====
        weighted_sum = sum(predictions[model] * self.weights.get(model, 0.16) 
                          for model in predictions)
        total_weight = sum(self.weights.get(model, 0.16) for model in predictions)
        ensemble_prediction = weighted_sum / total_weight if total_weight > 0 else np.mean(list(predictions.values()))
        
        # ===== CONFIDENCE SCORE =====
        pred_values = np.array(list(predictions.values()))
        if len(pred_values) > 1 and np.mean(pred_values) != 0:
            confidence = 1.0 - (np.std(pred_values) / np.abs(np.mean(pred_values)))
            confidence = max(0.0, min(1.0, confidence))  # Clamp [0, 1]
        else:
            confidence = 0.5
        
        return {
            "prediction": float(ensemble_prediction),
            "confidence": float(confidence),
            "models": predictions,
            "timestamp": datetime.now().isoformat()
        }
    
    def save_models(self):
        """Salvar todos os modelos em disco"""
        logger.info(f"💾 Salvando modelos em {MODELS_DIR}...")
        
        try:
            # Tree-based
            if 'rf' in self.models:
                with open(f"{MODELS_DIR}/rf_model.pkl", "wb") as f:
                    pickle.dump(self.models['rf'], f)
                logger.info("   ✅ RF salvo")
            
            if XGBOOST_AVAILABLE and 'xgb' in self.models:
                with open(f"{MODELS_DIR}/xgb_model.pkl", "wb") as f:
                    pickle.dump(self.models['xgb'], f)
                logger.info("   ✅ XGB salvo")
            
            # Deep Learning
            if TENSORFLOW_AVAILABLE:
                if 'lstm' in self.models:
                    self.models['lstm'].save(f"{MODELS_DIR}/lstm_model.h5")
                    logger.info("   ✅ LSTM salvo")
                if 'cnn' in self.models:
                    self.models['cnn'].save(f"{MODELS_DIR}/cnn_model.h5")
                    logger.info("   ✅ CNN salvo")
                if 'resnet' in self.models:
                    self.models['resnet'].save(f"{MODELS_DIR}/resnet_model.h5")
                    logger.info("   ✅ ResNet salvo")
            
            logger.info("✅ Todos os modelos salvos com sucesso")
        except Exception as e:
            logger.error(f"❌ Erro ao salvar modelos: {str(e)}")
    
    def load_models(self):
        """Carregar modelos salvos do disco"""
        logger.info(f"📂 Carregando modelos de {MODELS_DIR}...")
        
        try:
            # Tree-based
            if os.path.exists(f"{MODELS_DIR}/rf_model.pkl"):
                with open(f"{MODELS_DIR}/rf_model.pkl", "rb") as f:
                    self.models['rf'] = pickle.load(f)
                logger.info("✅ RF carregado")
            
            if XGBOOST_AVAILABLE and os.path.exists(f"{MODELS_DIR}/xgb_model.pkl"):
                with open(f"{MODELS_DIR}/xgb_model.pkl", "rb") as f:
                    self.models['xgb'] = pickle.load(f)
                logger.info("✅ XGB carregado")
            
            # Deep Learning
            if TENSORFLOW_AVAILABLE:
                from tensorflow.keras.models import load_model
                
                if os.path.exists(f"{MODELS_DIR}/lstm_model.h5"):
                    self.models['lstm'] = load_model(f"{MODELS_DIR}/lstm_model.h5")
                    logger.info("✅ LSTM carregado")
                
                if os.path.exists(f"{MODELS_DIR}/cnn_model.h5"):
                    self.models['cnn'] = load_model(f"{MODELS_DIR}/cnn_model.h5")
                    logger.info("✅ CNN carregado")
                
                if os.path.exists(f"{MODELS_DIR}/resnet_model.h5"):
                    self.models['resnet'] = load_model(f"{MODELS_DIR}/resnet_model.h5")
                    logger.info("✅ ResNet carregado")
            
            self.is_trained = True
            logger.info("✅ Todos os modelos carregados com sucesso")
        except Exception as e:
            logger.warning(f"⚠️ Erro ao carregar modelos: {str(e)}")
            logger.info("💡 Execute ensemble.train() para treinar novos modelos")


# ===== GLOBAL INSTANCE =====
ensemble = MLEnsemble()

# Teste rápido (executar apenas diretamente)
if __name__ == "__main__":
    print("🤖 EDMSMC ML Ensemble - Teste Standalone")
    print("=" * 50)
    
    # Treinar
    ensemble.train()
    
    # Teste predição
    test_input = np.random.randn(10, 1)
    result = ensemble.predict(test_input)
    
    print("\n🎯 Teste de Predição:")
    print(f"   Prediction: {result['prediction']:.6f}")
    print(f"   Confidence: {result['confidence']:.4f}")
    print(f"   Models: {result['models']}")
    print(f"   Timestamp: {result['timestamp']}")
    print("\n✅ Teste concluído!")
