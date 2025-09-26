"""
Test cases for AI agents
Human-in-the-Loop Medical Diagnosis Automation System
"""

import pytest
import asyncio
from datetime import datetime

from agents.medical_models import (
    MedicalCase, Patient, Symptom, LabResult, ImagingStudy,
    MedicalHistory, VitalSigns, Gender
)
from agents.symptom_analysis_agent import SymptomAnalysisAgent
from agents.differential_diagnosis_agent import DifferentialDiagnosisAgent
from agents.human_loop_coordinator_agent import HumanLoopCoordinatorAgent


def create_test_case():
    """Create a test medical case"""
    patient = Patient(
        age=45,
        gender=Gender.MALE,
        vital_signs=VitalSigns(
            temperature=37.8,
            heart_rate=95,
            blood_pressure_systolic=140,
            blood_pressure_diastolic=90,
            respiratory_rate=18,
            oxygen_saturation=98
        ),
        medical_history=MedicalHistory(
            past_medical_history=["Hypertension"],
            medications=["Lisinopril"],
            allergies=["Penicillin"]
        )
    )
    
    symptoms = [
        Symptom(
            name="Chest pain",
            severity=8,
            duration="2 hours"
        ),
        Symptom(
            name="Shortness of breath",
            severity=6,
            duration="1 hour"
        )
    ]
    
    lab_results = [
        LabResult(
            test_name="Troponin I",
            value="0.15",
            unit="ng/mL",
            status="elevated",
            critical=True
        )
    ]
    
    case = MedicalCase(
        patient=patient,
        chief_complaint="Chest pain and shortness of breath",
        symptoms=symptoms,
        lab_results=lab_results
    )
    
    return case


@pytest.fixture
def agent_config():
    """Agent configuration for testing"""
    return {
        "model": "gpt-4",
        "temperature": 0.1,
        "max_tokens": 1000,
        "timeout": 30,
        "confidence_threshold": 0.7
    }


@pytest.mark.asyncio
async def test_symptom_analysis_agent(agent_config):
    """Test symptom analysis agent"""
    agent = SymptomAnalysisAgent(agent_config)
    case = create_test_case()
    
    result = await agent.analyze_symptoms(case)
    
    assert result.agent_name == "symptom_analysis"
    assert result.status in ["completed", "error"]
    assert 0.0 <= result.confidence <= 1.0
    assert result.processing_time > 0


@pytest.mark.asyncio
async def test_differential_diagnosis_agent(agent_config):
    """Test differential diagnosis agent"""
    agent = DifferentialDiagnosisAgent(agent_config)
    case = create_test_case()
    
    # Mock symptom analysis result
    symptom_analysis = {
        "symptom_analysis": {
            "clusters": ["cardiovascular"],
            "severity_assessment": "severe",
            "risk_level": "high"
        }
    }
    
    result = await agent.generate_differential_diagnosis(case, symptom_analysis)
    
    assert result.agent_name == "differential_diagnosis"
    assert result.status in ["completed", "error"]
    assert 0.0 <= result.confidence <= 1.0
    assert result.processing_time > 0


@pytest.mark.asyncio
async def test_human_loop_coordinator_agent(agent_config):
    """Test human loop coordinator agent"""
    agent = HumanLoopCoordinatorAgent(agent_config)
    case = create_test_case()
    
    # Mock agent results
    agent_results = {
        "symptom_analysis": type('obj', (object,), {
            'confidence': 0.6,
            'result': {"red_flags": ["chest pain"]}
        })(),
        "differential_diagnosis": type('obj', (object,), {
            'confidence': 0.5,
            'result': {"primary_diagnosis": {"name": "Possible MI"}}
        })()
    }
    
    result = await agent.coordinate_human_review(case, agent_results)
    
    assert result.agent_name == "human_loop_coordinator"
    assert result.status in ["completed", "error"]
    assert 0.0 <= result.confidence <= 1.0
    assert result.processing_time > 0


def test_medical_case_creation():
    """Test medical case creation"""
    case = create_test_case()
    
    assert case.patient.age == 45
    assert case.patient.gender == Gender.MALE
    assert len(case.symptoms) == 2
    assert len(case.lab_results) == 1
    assert case.chief_complaint == "Chest pain and shortness of breath"


def test_symptom_creation():
    """Test symptom creation"""
    symptom = Symptom(
        name="Chest pain",
        severity=8,
        duration="2 hours"
    )
    
    assert symptom.name == "Chest pain"
    assert symptom.severity == 8
    assert symptom.duration == "2 hours"


def test_lab_result_creation():
    """Test lab result creation"""
    lab_result = LabResult(
        test_name="Troponin I",
        value="0.15",
        unit="ng/mL",
        status="elevated",
        critical=True
    )
    
    assert lab_result.test_name == "Troponin I"
    assert lab_result.value == "0.15"
    assert lab_result.unit == "ng/mL"
    assert lab_result.status == "elevated"
    assert lab_result.critical == True


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
