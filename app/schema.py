from pydantic import BaseModel, Field

class MOSFETDataInput(BaseModel):
    V_in: float = Field(..., description="Input voltage in Volts", ge=10.0, le=50.0)
    I_load: float = Field(..., description="Load current in Amperes", ge=0.5, le=30.0)
    T_junction: float = Field(..., description="Junction temperature in degrees Celsius", ge=30.0, le=150.0)
    V_ripple: float = Field(..., description="Output voltage ripple in milliVolts", ge=5.0, le=500.0)
    OperatingHours: float = Field(..., description="Accumulated operating time in hours", ge=0.0, le=10000.0)

    class Config:
        json_schema_extra = {
            "example": {
                "V_in": 24.0,
                "I_load": 12.5,
                "T_junction": 72.3,
                "V_ripple": 45.2,
                "OperatingHours": 2500.0
            }
        }

class PredictionResponse(BaseModel):
    failure_predicted: bool = Field(..., description="Binary prediction: True for warning/failure, False for Healthy")
    probability: float = Field(..., description="Probability of MOSFET failure (0.0 to 1.0)")
    status: str = Field(..., description="Status label of the component: 'HEALTHY' or 'CRITICAL'")
    metrics_log_id: str = Field(..., description="Unique prediction log ID")

class ReportRequest(BaseModel):
    V_in: float = Field(...)
    I_load: float = Field(...)
    T_junction: float = Field(...)
    V_ripple: float = Field(...)
    OperatingHours: float = Field(...)
    failure_predicted: bool = Field(...)
    probability: float = Field(...)
    status: str = Field(...)

class ReportResponse(BaseModel):
    report: str = Field(..., description="Markdown-formatted diagnostic and maintenance report")
    source: str = Field(..., description="Indicates whether the report is from 'Generative AI' or 'Deterministic Engine'")
