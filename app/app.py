"""
EDMSMC API v2.0 - FastAPI com CRUD + ML Ensemble
PostgreSQL 18 | Random Forest + XGBoost + Prophet
"""

from fastapi import FastAPI, HTTPException
from sqlalchemy import create_engine, text
from pydantic import BaseModel
from typing import List
from ml_models import ensemble
import numpy as np

# ===== DATABASE CONFIGURATION =====
DATABASE_URL = "postgresql://postgres:LObo124875$@localhost:5433/edmsmc"
engine = create_engine(DATABASE_URL)

# ===== FASTAPI INSTANCE =====
app = FastAPI(
    title="EDMSMC API v2.0",
    description="Smart Money Concept Ensemble ML Trading API",
    version="0.2.0"
)

# ===== PYDANTIC MODELS =====
class CandleCreate(BaseModel):
    """Model para criar novo candle"""
    asset: str
    timeframe: str
    open: float
    high: float
    low: float
    close: float
    volume: int

class CandleResponse(BaseModel):
    """Model para resposta de candle"""
    id: int
    timestamp: str
    asset: str
    timeframe: str
    open: float
    high: float
    low: float
    close: float
    volume: int

class CandlesListResponse(BaseModel):
    """Model para lista de candles"""
    asset: str
    timeframe: str
    count: int
    data: List[CandleResponse]

class PredictRequest(BaseModel):
    """Model para requisição de predição ML"""
    features: List[float]

class PredictResponse(BaseModel):
    """Model para resposta de predição ML"""
    status: str
    prediction: float
    confidence: float
    model_predictions: dict
    timestamp: str

# ===== HEALTH CHECK ENDPOINT =====
@app.get("/health", tags=["Health"])
def health():
    """
    Health check endpoint
    
    **Response:** Status da API
    """
    return {
        "status": "ok",
        "message": "EDMSMC API v2.0 running",
        "version": "0.2.0"
    }

# ===== CANDLES ENDPOINTS (CRUD) =====

@app.get("/api/v1/candles/{asset}/{timeframe}", response_model=CandlesListResponse, tags=["Candles"])
def get_candles(asset: str, timeframe: str, limit: int = 100):
    """
    Listar candles para um ativo e timeframe específico.
    
    **Parameters:**
    - `asset`: Símbolo do ativo (EURUSD, GBPUSD, etc)
    - `timeframe`: Timeframe (M5, M15, H1, D1, etc)
    - `limit`: Número de candles a retornar (máximo 1000)
    
    **Response:** Lista de candles ordenados por timestamp DESC
    
    **Example:**
    ```
    GET /api/v1/candles/EURUSD/M5?limit=50
    ```
    """
    try:
        if limit > 1000:
            limit = 1000
        
        with engine.connect() as conn:
            query = text("""
                SELECT id, timestamp, asset, timeframe, open, high, low, close, volume
                FROM candles
                WHERE asset = :asset AND timeframe = :timeframe
                ORDER BY timestamp DESC
                LIMIT :limit
            """)
            result = conn.execute(query, {
                "asset": asset.upper(),
                "timeframe": timeframe.upper(),
                "limit": limit
            })
            rows = result.fetchall()
            
            if not rows:
                return CandlesListResponse(
                    asset=asset.upper(),
                    timeframe=timeframe.upper(),
                    count=0,
                    data=[]
                )
            
            candles = [
                CandleResponse(
                    id=row[0],
                    timestamp=str(row[1]),
                    asset=row[2],
                    timeframe=row[3],
                    open=float(row[4]),
                    high=float(row[5]),
                    low=float(row[6]),
                    close=float(row[7]),
                    volume=int(row[8])
                )
                for row in rows
            ]
            
            return CandlesListResponse(
                asset=asset.upper(),
                timeframe=timeframe.upper(),
                count=len(candles),
                data=candles
            )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@app.post("/api/v1/candles", status_code=201, tags=["Candles"])
def insert_candle(candle: CandleCreate):
    """
    Inserir novo candle no banco.
    
    **Parameters (JSON):**
    - `asset`: Símbolo (EURUSD, GBPUSD, NZDUSD, etc)
    - `timeframe`: M5, M15, H1, H4, D1, W1, MN1
    - `open`, `high`, `low`, `close`: Preços (float)
    - `volume`: Volume de trades (int)
    
    **Response:** ID do candle inserido
    
    **Example:**
    ```
    {
        "asset": "EURUSD",
        "timeframe": "M5",
        "open": 1.0950,
        "high": 1.0960,
        "low": 1.0945,
        "close": 1.0955,
        "volume": 1000
    }
    ```
    """
    try:
        with engine.connect() as conn:
            query = text("""
                INSERT INTO candles (timestamp, asset, timeframe, open, high, low, close, volume)
                VALUES (NOW(), :asset, :timeframe, :open, :high, :low, :close, :volume)
                RETURNING id
            """)
            result = conn.execute(query, {
                "asset": candle.asset.upper(),
                "timeframe": candle.timeframe.upper(),
                "open": candle.open,
                "high": candle.high,
                "low": candle.low,
                "close": candle.close,
                "volume": candle.volume
            })
            conn.commit()
            candle_id = result.scalar()
            
            return {
                "status": "inserted",
                "id": candle_id,
                "asset": candle.asset.upper(),
                "message": f"Candle {candle_id} inserido com sucesso"
            }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@app.delete("/api/v1/candles/{candle_id}", tags=["Candles"])
def delete_candle(candle_id: int):
    """
    Deletar um candle pelo ID.
    
    **Parameters:**
    - `candle_id`: ID do candle a deletar
    
    **Response:** Status da deleção
    
    **Example:**
    ```
    DELETE /api/v1/candles/3
    ```
    """
    try:
        with engine.connect() as conn:
            # Verificar existência
            check_query = text("SELECT id FROM candles WHERE id = :id")
            result = conn.execute(check_query, {"id": candle_id})
            
            if not result.fetchone():
                raise HTTPException(status_code=404, detail=f"Candle {candle_id} não encontrado")
            
            # Deletar
            delete_query = text("DELETE FROM candles WHERE id = :id")
            conn.execute(delete_query, {"id": candle_id})
            conn.commit()
            
            return {
                "status": "deleted",
                "id": candle_id,
                "message": f"Candle {candle_id} deletado com sucesso"
            }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@app.get("/api/v1/stats", tags=["Stats"])
def get_stats():
    """
    Obter estatísticas do banco de candles.
    
    **Response:** Total de candles, ativos únicos, timeframes, datas
    """
    try:
        with engine.connect() as conn:
            query = text("""
                SELECT 
                    COUNT(*) as total_candles,
                    COUNT(DISTINCT asset) as unique_assets,
                    COUNT(DISTINCT timeframe) as unique_timeframes,
                    MIN(timestamp) as first_candle,
                    MAX(timestamp) as latest_candle
                FROM candles
            """)
            result = conn.execute(query)
            row = result.fetchone()
            
            return {
                "total_candles": row[0],
                "unique_assets": row[1],
                "unique_timeframes": row[2],
                "first_candle": str(row[3]) if row[3] else None,
                "latest_candle": str(row[4]) if row[4] else None
            }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")

# ===== ML PREDICTION ENDPOINT =====

@app.post("/api/v1/predict", response_model=PredictResponse, tags=["ML"])
def predict_candle(request: PredictRequest):
    """
    Predizer próximo candle com ML Ensemble (Random Forest + XGBoost + Prophet).
    
    **Parameters (JSON):**
    - `features`: Lista de 10 preços históricos (últimas 10 velas)
    
    **Response:** Predição + Confiança + Detalhes de cada modelo
    
    **Example:**
    ```
    {
        "features": [1.0950, 1.0955, 1.0960, 1.0958, 1.0965, 
                     1.0962, 1.0970, 1.0968, 1.0975, 1.0973]
    }
    ```
    
    **Response Example:**
    ```
    {
        "status": "success",
        "prediction": 1.0976,
        "confidence": 0.92,
        "model_predictions": {
            "rf": 1.0976,
            "xgb": 1.0978,
            "prophet": 1.0977
        },
        "timestamp": "2025-10-31T14:50:00.123456"
    }
    ```
    """
    try:
        if len(request.features) != 10:
            raise HTTPException(
                status_code=400,
                detail="Features deve ter exatamente 10 valores históricos"
            )
        
        # Converter para numpy array
        X = np.array(request.features).reshape(10, 1)
        
        # Predizer com ensemble
        result = ensemble.predict(X)
        
        return PredictResponse(
            status="success",
            prediction=result['prediction'],
            confidence=result['confidence'],
            model_predictions=result['models'],
            timestamp=result['timestamp']
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ML error: {str(e)}")

# ===== APP STARTUP =====
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
