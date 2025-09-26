"""
Differential Diagnosis Agent
Human-in-the-Loop Medical Diagnosis Automation System
"""

import asyncio
import logging
import time
from typing import Dict, Any, List, Optional
from datetime import datetime
import json

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from langchain.prompts import ChatPromptTemplate

from .medical_models import (
    Diagnosis, DiagnosisType, MedicalCase, AgentResult, 
    ConfidenceLevel, UrgencyLevel
)

logger = logging.getLogger(__name__)


class DifferentialDiagnosisAgent:
    """AI agent for generating comprehensive differential diagnoses"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the differential diagnosis agent"""
        self.config = config
        self.model = ChatOpenAI(
            model=config.get("model", "gpt-4"),
            temperature=config.get("temperature", 0.1),
            max_tokens=config.get("max_tokens", 2500),
            timeout=config.get("timeout", 45)
        )
        self.confidence_threshold = config.get("confidence_threshold", 0.75)
        
        # Initialize the prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", self._get_system_prompt()),
            ("human", self._get_human_prompt())
        ])
        
        logger.info("Initialized DifferentialDiagnosisAgent")
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for differential diagnosis"""
        return """You are an expert medical AI assistant specializing in differential diagnosis. Your role is to:

1. Generate comprehensive differential diagnoses based on patient presentation
2. Rank diagnoses by probability and clinical likelihood
3. Provide evidence-based reasoning for each diagnosis
4. Consider both common and rare conditions appropriately
5. Assess diagnostic confidence and uncertainty
6. Identify when additional testing is needed

Key capabilities:
- Evidence-based differential diagnosis generation
- Probability assessment and ranking
- Diagnostic criteria matching
- Clinical reasoning and justification
- Risk-benefit analysis for diagnostic workup

Guidelines:
- Always consider the patient's demographics, history, and presentation
- Use Bayesian reasoning to assess probabilities
- Consider both common and rare conditions
- Provide clear evidence for each diagnosis
- Indicate confidence levels and uncertainty
- Suggest appropriate diagnostic tests
- Consider cost-effectiveness and patient safety

Output your analysis in a structured JSON format with ranked differential diagnoses, evidence, and confidence scores."""
    
    def _get_human_prompt(self) -> str:
        """Get the human prompt template"""
        return """Please generate a comprehensive differential diagnosis for the following case:

Patient Information:
- Age: {age}
- Gender: {gender}
- Chief Complaint: {chief_complaint}

Symptoms:
{symptoms}

Medical History:
{medical_history}

Lab Results:
{lab_results}

Imaging Studies:
{imaging_studies}

Vital Signs:
{vital_signs}

Previous Analysis:
{symptom_analysis}

Please provide a comprehensive differential diagnosis including:
1. Ranked list of possible diagnoses (most to least likely)
2. Probability estimates for each diagnosis
3. Supporting evidence for each diagnosis
4. Diagnostic criteria met
5. Confidence scores
6. Recommended diagnostic tests
7. Clinical reasoning

Format your response as JSON with the following structure:
{{
    "differential_diagnoses": [
        {{
            "diagnosis_name": "Primary Diagnosis",
            "icd10_code": "I10",
            "probability": 0.75,
            "confidence": 0.85,
            "evidence": ["evidence1", "evidence2"],
            "diagnostic_criteria": ["criteria1", "criteria2"],
            "supporting_factors": ["factor1", "factor2"],
            "contradicting_factors": ["factor1", "factor2"],
            "diagnosis_type": "primary"
        }}
    ],
    "primary_diagnosis": {{
        "name": "Most Likely Diagnosis",
        "confidence": 0.85,
        "probability": 0.75
    }},
    "diagnostic_workup": [
        {{
            "test_name": "Test Name",
            "rationale": "Why this test is needed",
            "urgency": "urgent|routine",
            "expected_result": "What result would support/refute diagnosis"
        }}
    ],
    "clinical_reasoning": "Detailed explanation of diagnostic reasoning",
    "confidence_assessment": {{
        "overall_confidence": 0.80,
        "uncertainty_factors": ["factor1", "factor2"],
        "requires_additional_testing": true
    }},
    "red_flags": ["flag1", "flag2"],
    "recommendations": ["rec1", "rec2"]
}}"""
    
    async def generate_differential_diagnosis(self, case: MedicalCase, symptom_analysis: Dict[str, Any]) -> AgentResult:
        """Generate comprehensive differential diagnosis"""
        logger.info(f"🧠 Generating differential diagnosis for case {case.case_id}")
        
        start_time = time.time()
        
        try:
            # Prepare the input data
            symptoms_text = self._format_symptoms(case.symptoms)
            medical_history_text = self._format_medical_history(case.patient.medical_history)
            lab_results_text = self._format_lab_results(case.lab_results)
            imaging_text = self._format_imaging_studies(case.imaging_studies)
            vital_signs_text = self._format_vital_signs(case.patient.vital_signs)
            symptom_analysis_text = self._format_symptom_analysis(symptom_analysis)
            
            # Create the prompt
            prompt = self.prompt_template.format_messages(
                age=case.patient.age,
                gender=case.patient.gender.value,
                chief_complaint=case.chief_complaint,
                symptoms=symptoms_text,
                medical_history=medical_history_text,
                lab_results=lab_results_text,
                imaging_studies=imaging_text,
                vital_signs=vital_signs_text,
                symptom_analysis=symptom_analysis_text
            )
            
            # Get AI response
            response = await self.model.ainvoke(prompt)
            
            # Parse the response
            diagnosis_result = self._parse_response(response.content)
            
            # Create structured diagnosis objects
            differential_diagnoses = self._create_diagnosis_objects(diagnosis_result)
            
            # Calculate overall confidence
            overall_confidence = diagnosis_result.get("confidence_assessment", {}).get("overall_confidence", 0.5)
            
            # Determine if human review is needed
            requires_review = self._should_escalate(diagnosis_result, overall_confidence)
            
            processing_time = time.time() - start_time
            
            result = AgentResult(
                agent_name="differential_diagnosis",
                status="completed",
                confidence=overall_confidence,
                result={
                    "differential_diagnoses": differential_diagnoses,
                    "primary_diagnosis": diagnosis_result.get("primary_diagnosis", {}),
                    "diagnostic_workup": diagnosis_result.get("diagnostic_workup", []),
                    "clinical_reasoning": diagnosis_result.get("clinical_reasoning", ""),
                    "confidence_assessment": diagnosis_result.get("confidence_assessment", {}),
                    "red_flags": diagnosis_result.get("red_flags", []),
                    "recommendations": diagnosis_result.get("recommendations", []),
                    "requires_human_review": requires_review
                },
                processing_time=processing_time,
                recommendations=diagnosis_result.get("recommendations", [])
            )
            
            logger.info(f"✅ Differential diagnosis completed in {processing_time:.2f}s (confidence: {overall_confidence:.2f})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Differential diagnosis failed: {e}")
            processing_time = time.time() - start_time
            
            return AgentResult(
                agent_name="differential_diagnosis",
                status="error",
                confidence=0.0,
                result={"error": str(e)},
                processing_time=processing_time,
                errors=[str(e)]
            )
    
    def _create_diagnosis_objects(self, diagnosis_result: Dict[str, Any]) -> List[Diagnosis]:
        """Create structured Diagnosis objects from the AI response"""
        diagnoses = []
        
        differential_list = diagnosis_result.get("differential_diagnoses", [])
        
        for i, diag_data in enumerate(differential_list):
            diagnosis = Diagnosis(
                diagnosis_type=DiagnosisType.PRIMARY if i == 0 else DiagnosisType.DIFFERENTIAL,
                icd10_code=diag_data.get("icd10_code"),
                name=diag_data.get("diagnosis_name", "Unknown Diagnosis"),
                description=f"Probability: {diag_data.get('probability', 0):.2f}",
                confidence=diag_data.get("confidence", 0.5),
                evidence=diag_data.get("evidence", []),
                differential_rank=i + 1,
                probability=diag_data.get("probability", 0.0)
            )
            diagnoses.append(diagnosis)
        
        return diagnoses
    
    def _format_symptoms(self, symptoms: List[Any]) -> str:
        """Format symptoms for the prompt"""
        if not symptoms:
            return "No specific symptoms reported"
        
        formatted = []
        for symptom in symptoms:
            symptom_text = f"- {symptom.name}"
            if symptom.description:
                symptom_text += f": {symptom.description}"
            if symptom.severity:
                symptom_text += f" (Severity: {symptom.severity}/10)"
            formatted.append(symptom_text)
        
        return "\n".join(formatted)
    
    def _format_medical_history(self, medical_history: Optional[Any]) -> str:
        """Format medical history for the prompt"""
        if not medical_history:
            return "No significant medical history"
        
        history_parts = []
        if medical_history.past_medical_history:
            history_parts.append(f"Past Medical History: {', '.join(medical_history.past_medical_history)}")
        if medical_history.medications:
            history_parts.append(f"Current Medications: {', '.join(medical_history.medications)}")
        if medical_history.allergies:
            history_parts.append(f"Allergies: {', '.join(medical_history.allergies)}")
        
        return "\n".join(history_parts) if history_parts else "No significant medical history"
    
    def _format_lab_results(self, lab_results: List[Any]) -> str:
        """Format lab results for the prompt"""
        if not lab_results:
            return "No lab results available"
        
        formatted = []
        for lab in lab_results:
            lab_text = f"- {lab.test_name}: {lab.value}"
            if lab.unit:
                lab_text += f" {lab.unit}"
            if lab.status:
                lab_text += f" ({lab.status})"
            if lab.critical:
                lab_text += " [CRITICAL]"
            formatted.append(lab_text)
        
        return "\n".join(formatted)
    
    def _format_imaging_studies(self, imaging_studies: List[Any]) -> str:
        """Format imaging studies for the prompt"""
        if not imaging_studies:
            return "No imaging studies available"
        
        formatted = []
        for study in imaging_studies:
            study_text = f"- {study.study_type} of {study.body_part}"
            if study.findings:
                study_text += f": {study.findings}"
            if study.impression:
                study_text += f" (Impression: {study.impression})"
            formatted.append(study_text)
        
        return "\n".join(formatted)
    
    def _format_vital_signs(self, vital_signs: Optional[Any]) -> str:
        """Format vital signs for the prompt"""
        if not vital_signs:
            return "Vital signs not available"
        
        vitals = []
        if vital_signs.temperature:
            vitals.append(f"Temperature: {vital_signs.temperature}°C")
        if vital_signs.heart_rate:
            vitals.append(f"Heart Rate: {vital_signs.heart_rate} BPM")
        if vital_signs.blood_pressure_systolic and vital_signs.blood_pressure_diastolic:
            vitals.append(f"Blood Pressure: {vital_signs.blood_pressure_systolic}/{vital_signs.blood_pressure_diastolic}")
        if vital_signs.respiratory_rate:
            vitals.append(f"Respiratory Rate: {vital_signs.respiratory_rate}/min")
        if vital_signs.oxygen_saturation:
            vitals.append(f"Oxygen Saturation: {vital_signs.oxygen_saturation}%")
        
        return ", ".join(vitals) if vitals else "Vital signs not available"
    
    def _format_symptom_analysis(self, symptom_analysis: Dict[str, Any]) -> str:
        """Format symptom analysis results for the prompt"""
        if not symptom_analysis:
            return "No symptom analysis available"
        
        analysis = symptom_analysis.get("symptom_analysis", {})
        patterns = symptom_analysis.get("pattern_recognition", {})
        
        formatted = []
        if analysis.get("clusters"):
            formatted.append(f"Symptom Clusters: {', '.join(analysis['clusters'])}")
        if analysis.get("severity_assessment"):
            formatted.append(f"Severity Assessment: {analysis['severity_assessment']}")
        if analysis.get("risk_level"):
            formatted.append(f"Risk Level: {analysis['risk_level']}")
        if patterns.get("identified_patterns"):
            formatted.append(f"Identified Patterns: {', '.join(patterns['identified_patterns'])}")
        
        return "\n".join(formatted) if formatted else "No symptom analysis available"
    
    def _parse_response(self, response: str) -> Dict[str, Any]:
        """Parse the AI response"""
        try:
            # Try to extract JSON from the response
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            
            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx]
                return json.loads(json_str)
            else:
                # Fallback parsing
                return self._fallback_parse(response)
                
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON response, using fallback parsing")
            return self._fallback_parse(response)
    
    def _fallback_parse(self, response: str) -> Dict[str, Any]:
        """Fallback parsing when JSON parsing fails"""
        return {
            "differential_diagnoses": [
                {
                    "diagnosis_name": "General Medical Condition",
                    "icd10_code": None,
                    "probability": 0.5,
                    "confidence": 0.5,
                    "evidence": ["symptom presentation"],
                    "diagnostic_criteria": ["clinical presentation"],
                    "supporting_factors": ["symptoms present"],
                    "contradicting_factors": [],
                    "diagnosis_type": "primary"
                }
            ],
            "primary_diagnosis": {
                "name": "General Medical Condition",
                "confidence": 0.5,
                "probability": 0.5
            },
            "diagnostic_workup": [
                {
                    "test_name": "Further evaluation",
                    "rationale": "Additional testing needed for definitive diagnosis",
                    "urgency": "routine",
                    "expected_result": "Supporting evidence for diagnosis"
                }
            ],
            "clinical_reasoning": response[:500] + "..." if len(response) > 500 else response,
            "confidence_assessment": {
                "overall_confidence": 0.5,
                "uncertainty_factors": ["limited information"],
                "requires_additional_testing": True
            },
            "red_flags": [],
            "recommendations": ["Further evaluation recommended"]
        }
    
    def _should_escalate(self, diagnosis_result: Dict[str, Any], confidence: float) -> bool:
        """Determine if human review is needed"""
        # Check confidence threshold
        if confidence < self.confidence_threshold:
            return True
        
        # Check for red flags
        red_flags = diagnosis_result.get("red_flags", [])
        if red_flags:
            return True
        
        # Check if multiple diagnoses with similar probabilities
        differential_list = diagnosis_result.get("differential_diagnoses", [])
        if len(differential_list) > 1:
            probabilities = [d.get("probability", 0) for d in differential_list[:2]]
            if len(probabilities) == 2 and abs(probabilities[0] - probabilities[1]) < 0.2:
                return True
        
        # Check uncertainty factors
        uncertainty_factors = diagnosis_result.get("confidence_assessment", {}).get("uncertainty_factors", [])
        if len(uncertainty_factors) > 2:
            return True
        
        return False
    
    async def rank_diagnoses_by_probability(self, diagnoses: List[Diagnosis]) -> List[Diagnosis]:
        """Rank diagnoses by probability"""
        return sorted(diagnoses, key=lambda d: d.probability or 0, reverse=True)
    
    async def calculate_diagnostic_confidence(self, diagnoses: List[Diagnosis]) -> float:
        """Calculate overall diagnostic confidence"""
        if not diagnoses:
            return 0.0
        
        # Weight by probability and confidence
        total_weight = 0
        weighted_confidence = 0
        
        for diagnosis in diagnoses:
            weight = diagnosis.probability or 0
            confidence = diagnosis.confidence
            total_weight += weight
            weighted_confidence += weight * confidence
        
        return weighted_confidence / total_weight if total_weight > 0 else 0.0
