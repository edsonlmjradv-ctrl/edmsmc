"""
EDMSMC ML Training Script - Fine-tune com dados reais PostgreSQL
Treina RF + XGBoost com 1000+ candles históricos
"""

import numpy as np
import pandas as pd
import logging
import time
from sqlalchemy import create_engine, text
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from ml_models import ensemble

# ===== LOGGING =====
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - TRAIN - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ===== DATABASE CONNECTION =====
DATABASE_URL = "postgresql://postgres:LObo124875$@localhost:5433/edmsmc"
engine = create_engine(DATABASE_URL)

def generate_synthetic_df(n_samples: int) -> pd.DataFrame:
    """Gerar dados sintéticos para teste"""
    logger.info(f"📊 Gerando {n_samples} candles sintéticos...")
    
    t = np.arange(n_samples)
    trend = 0.001 * t
    seasonality = 0.05 * np.sin(2 * np.pi * t / 60)
    noise = np.random.normal(0, 0.02, n_samples)
    prices = 1.0 + trend + seasonality + noise
    
    return pd.DataFrame({
        'id': range(n_samples),
        'timestamp': pd.date_range('2025-01-01', periods=n_samples, freq='5min'),
        'asset': ['EURUSD'] * n_samples,
        'timeframe': ['M5'] * n_samples,
        'open': prices,
        'high': prices + 0.002,
        'low': prices - 0.002,
        'close': prices,
        'volume': np.random.randint(1000, 5000, n_samples)
    })

def fetch_candles_from_db(limit: int = 1000) -> pd.DataFrame:
    """Buscar candles históricos do PostgreSQL"""
    logger.info(f"📊 Buscando candles do banco de dados...")
    
    try:
        query = """
        SELECT id, timestamp, asset, timeframe, open, high, low, close, volume
        FROM candles
        ORDER BY timestamp ASC
        LIMIT :limit
        """
        
        df = pd.read_sql(query, engine, params={"limit": limit})
        
        if len(df) == 0:
            logger.warning("⚠️ Nenhum candle no banco! Gerando sintéticos...")
            return None
        
        logger.info(f"✅ {len(df)} candles carregados")
        return df
    
    except Exception as e:
        logger.error(f"❌ Erro ao buscar: {str(e)}")
        return None

def prepare_features(df: pd.DataFrame) -> tuple:
    """Preparar features e targets de série temporal"""
    logger.info("🔧 Preparando features...")
    
    prices = df['close'].values
    
    X = []
    y = []
    lookback = 10
    
    for i in range(lookback, len(prices) - 1):
        X.append(prices[i-lookback:i])
        y.append(prices[i+1])
    
    X = np.array(X)
    y = np.array(y)
    
    if len(X) < 20:
        logger.warning(f"⚠️ Poucos samples ({len(X)}). Gerando dados adicionais...")
        synthetic_df = generate_synthetic_df(1000)
        synthetic_prices = synthetic_df['close'].values
        
        for i in range(lookback, len(synthetic_prices) - 1):
            X = np.append(X, [synthetic_prices[i-lookback:i]], axis=0)
            y = np.append(y, synthetic_prices[i+1])
    
    logger.info(f"✅ Features: X {X.shape}, y {y.shape}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    logger.info(f"   Train: {len(X_train)} | Test: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test

def train_and_evaluate():
    """Treinar ML ensemble e avaliar"""
    logger.info("=" * 70)
    logger.info("🎓 EDMSMC ML Training - Fine-tune")
    logger.info("=" * 70)
    
    # Fetch dados
    df = fetch_candles_from_db(limit=1000)
    
    if df is None or len(df) < 20:
        logger.info("📊 Usando dados 100% sintéticos...")
        df = generate_synthetic_df(1000)
    
    # Preparar features
    X_train, X_test, y_train, y_test = prepare_features(df)
    
    # Treinar
    logger.info("\n🤖 Treinando ensemble...")
    start = time.time()
    ensemble.train(X_train, y_train)
    elapsed = time.time() - start
    logger.info(f"✅ Treino concluído em {elapsed:.2f}s")
    
    # Avaliar
    logger.info("\n📈 Avaliando performance...")
    
    X_test_2d = X_test.reshape(X_test.shape[0], -1)
    
    # Random Forest
    try:
        if 'rf' in ensemble.models:
            rf_pred = ensemble.models['rf'].predict(X_test_2d)
            rf_r2 = r2_score(y_test, rf_pred)
            rf_mae = mean_absolute_error(y_test, rf_pred)
            rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
            
            logger.info(f"🌲 Random Forest:")
            logger.info(f"   R² Score: {rf_r2:.6f}")
            logger.info(f"   MAE: {rf_mae:.6f}")
            logger.info(f"   RMSE: {rf_rmse:.6f}")
    except Exception as e:
        logger.error(f"❌ RF error: {str(e)}")
    
    # XGBoost
    try:
        if 'xgb' in ensemble.models:
            xgb_pred = ensemble.models['xgb'].predict(X_test_2d)
            xgb_r2 = r2_score(y_test, xgb_pred)
            xgb_mae = mean_absolute_error(y_test, xgb_pred)
            xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
            
            logger.info(f"🚀 XGBoost:")
            logger.info(f"   R² Score: {xgb_r2:.6f}")
            logger.info(f"   MAE: {xgb_mae:.6f}")
            logger.info(f"   RMSE: {xgb_rmse:.6f}")
    except Exception as e:
        logger.error(f"❌ XGB error: {str(e)}")
    
    # Predições ensemble
    logger.info("\n🎯 Testando predições ensemble...")
    
    test_samples = min(3, len(X_test))
    for i in range(test_samples):
        result = ensemble.predict(X_test[i])
        actual = y_test[i]
        pred = result['prediction']
        conf = result['confidence']
        error = abs(pred - actual)
        
        logger.info(f"   Sample {i+1}: Pred={pred:.6f} Real={actual:.6f} Error={error:.6f} Conf={conf:.4f}")
    
    logger.info("\n✅ Fine-tune ML concluído!")
    logger.info("=" * 70)

if __name__ == "__main__":
    train_and_evaluate()
