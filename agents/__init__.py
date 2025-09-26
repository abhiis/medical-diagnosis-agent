"""
Medical Diagnosis AI Agents Package
Human-in-the-Loop Medical Diagnosis Automation System
"""

__version__ = "1.0.0"
__author__ = "Medical AI Team"

# Import all agents for easy access
from .symptom_analysis_agent import SymptomAnalysisAgent
from .medical_history_agent import MedicalHistoryAgent
from .lab_results_agent import LabResultsAgent
from .imaging_analysis_agent import ImagingAnalysisAgent
from .differential_diagnosis_agent import DifferentialDiagnosisAgent
from .risk_assessment_agent import RiskAssessmentAgent
from .treatment_recommendation_agent import TreatmentRecommendationAgent
from .human_loop_coordinator_agent import HumanLoopCoordinatorAgent

__all__ = [
    "SymptomAnalysisAgent",
    "MedicalHistoryAgent", 
    "LabResultsAgent",
    "ImagingAnalysisAgent",
    "DifferentialDiagnosisAgent",
    "RiskAssessmentAgent",
    "TreatmentRecommendationAgent",
    "HumanLoopCoordinatorAgent"
]
