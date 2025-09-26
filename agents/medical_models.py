"""
Medical Data Models and Schemas
Human-in-the-Loop Medical Diagnosis Automation System
"""

from typing import List, Dict, Any, Optional, Union
from datetime import datetime, date
from enum import Enum
from pydantic import BaseModel, Field, validator
import uuid


class Gender(str, Enum):
    """Patient gender enumeration"""
    MALE = "M"
    FEMALE = "F"
    OTHER = "O"
    UNKNOWN = "U"


class UrgencyLevel(str, Enum):
    """Medical urgency levels"""
    CRITICAL = "critical"
    URGENT = "urgent"
    ROUTINE = "routine"
    ELECTIVE = "elective"


class ConfidenceLevel(str, Enum):
    """Confidence levels for AI predictions"""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class CaseStatus(str, Enum):
    """Case processing status"""
    PENDING = "pending"
    PROCESSING = "processing"
    AI_DIAGNOSIS = "ai_diagnosis"
    HUMAN_REVIEW = "human_review"
    COMPLETED = "completed"
    ESCALATED = "escalated"
    ERROR = "error"


class DiagnosisType(str, Enum):
    """Types of diagnoses"""
    PRIMARY = "primary"
    SECONDARY = "secondary"
    DIFFERENTIAL = "differential"
    RULE_OUT = "rule_out"


class VitalSigns(BaseModel):
    """Patient vital signs"""
    temperature: Optional[float] = Field(None, ge=30.0, le=45.0, description="Body temperature in Celsius")
    heart_rate: Optional[int] = Field(None, ge=30, le=300, description="Heart rate in BPM")
    blood_pressure_systolic: Optional[int] = Field(None, ge=60, le=300, description="Systolic blood pressure")
    blood_pressure_diastolic: Optional[int] = Field(None, ge=30, le=200, description="Diastolic blood pressure")
    respiratory_rate: Optional[int] = Field(None, ge=5, le=60, description="Respiratory rate per minute")
    oxygen_saturation: Optional[float] = Field(None, ge=70.0, le=100.0, description="Oxygen saturation percentage")
    weight: Optional[float] = Field(None, ge=0.5, le=500.0, description="Weight in kg")
    height: Optional[float] = Field(None, ge=30.0, le=250.0, description="Height in cm")
    bmi: Optional[float] = Field(None, ge=10.0, le=80.0, description="Body Mass Index")
    timestamp: Optional[datetime] = Field(default_factory=datetime.now)


class Symptom(BaseModel):
    """Individual symptom"""
    name: str = Field(..., description="Symptom name")
    description: Optional[str] = Field(None, description="Detailed symptom description")
    severity: Optional[int] = Field(None, ge=1, le=10, description="Symptom severity (1-10)")
    duration: Optional[str] = Field(None, description="Duration of symptom")
    onset: Optional[str] = Field(None, description="Onset pattern")
    frequency: Optional[str] = Field(None, description="Frequency of occurrence")
    triggers: Optional[List[str]] = Field(None, description="Known triggers")
    alleviating_factors: Optional[List[str]] = Field(None, description="Factors that alleviate symptom")
    associated_symptoms: Optional[List[str]] = Field(None, description="Associated symptoms")


class LabResult(BaseModel):
    """Laboratory test result"""
    test_name: str = Field(..., description="Name of the lab test")
    value: Union[float, str] = Field(..., description="Test result value")
    unit: Optional[str] = Field(None, description="Unit of measurement")
    reference_range: Optional[str] = Field(None, description="Normal reference range")
    status: Optional[str] = Field(None, description="Result status (normal, high, low, critical)")
    critical: bool = Field(False, description="Whether this is a critical value")
    timestamp: Optional[datetime] = Field(default_factory=datetime.now)
    lab_id: Optional[str] = Field(None, description="Laboratory identifier")


class MedicalHistory(BaseModel):
    """Patient medical history"""
    past_medical_history: List[str] = Field(default_factory=list, description="Past medical conditions")
    surgical_history: List[str] = Field(default_factory=list, description="Previous surgeries")
    family_history: List[str] = Field(default_factory=list, description="Family medical history")
    social_history: Dict[str, Any] = Field(default_factory=dict, description="Social history")
    medications: List[str] = Field(default_factory=list, description="Current medications")
    allergies: List[str] = Field(default_factory=list, description="Known allergies")
    immunizations: List[str] = Field(default_factory=list, description="Immunization history")


class ImagingStudy(BaseModel):
    """Medical imaging study"""
    study_type: str = Field(..., description="Type of imaging study")
    body_part: str = Field(..., description="Body part imaged")
    findings: Optional[str] = Field(None, description="Imaging findings")
    impression: Optional[str] = Field(None, description="Radiologist impression")
    recommendations: Optional[str] = Field(None, description="Follow-up recommendations")
    timestamp: Optional[datetime] = Field(default_factory=datetime.now)
    image_path: Optional[str] = Field(None, description="Path to image file")
    dicom_available: bool = Field(False, description="Whether DICOM data is available")


class Diagnosis(BaseModel):
    """Medical diagnosis"""
    diagnosis_type: DiagnosisType = Field(..., description="Type of diagnosis")
    icd10_code: Optional[str] = Field(None, description="ICD-10 diagnosis code")
    name: str = Field(..., description="Diagnosis name")
    description: Optional[str] = Field(None, description="Diagnosis description")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    evidence: List[str] = Field(default_factory=list, description="Supporting evidence")
    differential_rank: Optional[int] = Field(None, description="Rank in differential diagnosis")
    probability: Optional[float] = Field(None, ge=0.0, le=1.0, description="Probability of diagnosis")


class TreatmentRecommendation(BaseModel):
    """Treatment recommendation"""
    treatment_type: str = Field(..., description="Type of treatment")
    name: str = Field(..., description="Treatment name")
    description: Optional[str] = Field(None, description="Treatment description")
    dosage: Optional[str] = Field(None, description="Recommended dosage")
    frequency: Optional[str] = Field(None, description="Frequency of administration")
    duration: Optional[str] = Field(None, description="Treatment duration")
    contraindications: List[str] = Field(default_factory=list, description="Contraindications")
    side_effects: List[str] = Field(default_factory=list, description="Potential side effects")
    monitoring: List[str] = Field(default_factory=list, description="Required monitoring")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in recommendation")


class RiskAssessment(BaseModel):
    """Risk assessment result"""
    overall_risk_score: float = Field(..., ge=0.0, le=1.0, description="Overall risk score")
    urgency_level: UrgencyLevel = Field(..., description="Urgency level")
    risk_factors: List[str] = Field(default_factory=list, description="Identified risk factors")
    protective_factors: List[str] = Field(default_factory=list, description="Protective factors")
    complications: List[str] = Field(default_factory=list, description="Potential complications")
    prognosis: Optional[str] = Field(None, description="Prognosis assessment")
    follow_up_required: bool = Field(False, description="Whether follow-up is required")
    follow_up_timeframe: Optional[str] = Field(None, description="Recommended follow-up timeframe")


class Patient(BaseModel):
    """Patient information"""
    patient_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique patient identifier")
    age: int = Field(..., ge=0, le=150, description="Patient age")
    gender: Gender = Field(..., description="Patient gender")
    vital_signs: Optional[VitalSigns] = Field(None, description="Current vital signs")
    medical_history: Optional[MedicalHistory] = Field(None, description="Medical history")
    
    @validator('age')
    def validate_age(cls, v):
        if v < 0 or v > 150:
            raise ValueError('Age must be between 0 and 150')
        return v


class MedicalCase(BaseModel):
    """Complete medical case"""
    case_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique case identifier")
    patient: Patient = Field(..., description="Patient information")
    chief_complaint: str = Field(..., description="Primary complaint")
    symptoms: List[Symptom] = Field(default_factory=list, description="Patient symptoms")
    lab_results: List[LabResult] = Field(default_factory=list, description="Laboratory results")
    imaging_studies: List[ImagingStudy] = Field(default_factory=list, description="Imaging studies")
    status: CaseStatus = Field(default=CaseStatus.PENDING, description="Case processing status")
    created_at: datetime = Field(default_factory=datetime.now, description="Case creation timestamp")
    updated_at: Optional[datetime] = Field(None, description="Last update timestamp")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class DiagnosisResult(BaseModel):
    """AI diagnosis result"""
    case_id: str = Field(..., description="Associated case ID")
    primary_diagnosis: Optional[Diagnosis] = Field(None, description="Primary diagnosis")
    differential_diagnoses: List[Diagnosis] = Field(default_factory=list, description="Differential diagnoses")
    risk_assessment: Optional[RiskAssessment] = Field(None, description="Risk assessment")
    treatment_recommendations: List[TreatmentRecommendation] = Field(default_factory=list, description="Treatment recommendations")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Overall confidence score")
    requires_human_review: bool = Field(False, description="Whether human review is required")
    escalation_reason: Optional[str] = Field(None, description="Reason for escalation")
    processing_time: float = Field(..., description="Processing time in seconds")
    agent_results: Dict[str, Any] = Field(default_factory=dict, description="Individual agent results")
    created_at: datetime = Field(default_factory=datetime.now, description="Result creation timestamp")


class HumanReview(BaseModel):
    """Human review and feedback"""
    review_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Review identifier")
    case_id: str = Field(..., description="Associated case ID")
    reviewer_id: str = Field(..., description="Reviewing physician ID")
    reviewer_specialty: str = Field(..., description="Reviewer specialty")
    diagnosis_agreement: bool = Field(..., description="Agreement with AI diagnosis")
    diagnosis_accuracy: Optional[float] = Field(None, ge=0.0, le=1.0, description="Diagnosis accuracy rating")
    treatment_appropriateness: Optional[float] = Field(None, ge=0.0, le=1.0, description="Treatment appropriateness rating")
    system_usefulness: Optional[float] = Field(None, ge=0.0, le=1.0, description="System usefulness rating")
    feedback_comments: Optional[str] = Field(None, description="Additional feedback")
    final_diagnosis: Optional[Diagnosis] = Field(None, description="Final diagnosis after review")
    final_treatment: Optional[TreatmentRecommendation] = Field(None, description="Final treatment recommendation")
    review_timestamp: datetime = Field(default_factory=datetime.now, description="Review timestamp")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class AgentResult(BaseModel):
    """Individual agent processing result"""
    agent_name: str = Field(..., description="Name of the agent")
    status: str = Field(..., description="Processing status")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Agent confidence")
    result: Dict[str, Any] = Field(..., description="Agent-specific results")
    processing_time: float = Field(..., description="Processing time in seconds")
    errors: List[str] = Field(default_factory=list, description="Any errors encountered")
    recommendations: List[str] = Field(default_factory=list, description="Agent recommendations")
    timestamp: datetime = Field(default_factory=datetime.now, description="Result timestamp")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class SystemMetrics(BaseModel):
    """System performance metrics"""
    total_cases_processed: int = Field(0, description="Total cases processed")
    ai_diagnoses: int = Field(0, description="Cases diagnosed by AI")
    human_reviews: int = Field(0, description="Cases requiring human review")
    average_confidence: float = Field(0.0, description="Average confidence score")
    average_processing_time: float = Field(0.0, description="Average processing time")
    accuracy_rate: float = Field(0.0, description="Diagnosis accuracy rate")
    human_agreement_rate: float = Field(0.0, description="Human-AI agreement rate")
    escalation_rate: float = Field(0.0, description="Human escalation rate")
    system_uptime: float = Field(0.0, description="System uptime percentage")
    last_updated: datetime = Field(default_factory=datetime.now, description="Last metrics update")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }
