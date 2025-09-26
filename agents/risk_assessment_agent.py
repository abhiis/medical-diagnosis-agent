"""
Risk Assessment Agent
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

from .medical_models import RiskAssessment, UrgencyLevel, MedicalCase, AgentResult

logger = logging.getLogger(__name__)


class RiskAssessmentAgent:
    """AI agent for assessing patient risk and urgency"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the risk assessment agent"""
        self.config = config
        self.model = ChatOpenAI(
            model=config.get("model", "gpt-4"),
            temperature=config.get("temperature", 0.05),
            max_tokens=config.get("max_tokens", 1200),
            timeout=config.get("timeout", 30)
        )
        self.confidence_threshold = config.get("confidence_threshold", 0.85)
        
        # Initialize the prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", self._get_system_prompt()),
            ("human", self._get_human_prompt())
        ])
        
        logger.info("Initialized RiskAssessmentAgent")
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for risk assessment"""
        return """You are an expert medical AI assistant specializing in patient risk assessment and stratification. Your role is to:

1. Assess patient risk levels with high accuracy and clinical relevance
2. Identify risk factors and protective factors
3. Determine urgency levels and care priorities
4. Predict potential complications and outcomes
5. Provide evidence-based risk stratification
6. Recommend appropriate monitoring and follow-up

Key capabilities:
- Risk factor identification and weighting
- Urgency level classification
- Complication prediction
- Outcome assessment
- Resource allocation guidance
- Evidence-based risk scoring

Guidelines:
- Always consider the patient's demographics, history, and presentation
- Use evidence-based risk assessment tools and criteria
- Consider both modifiable and non-modifiable risk factors
- Assess immediate and long-term risks
- Provide clear urgency classifications
- Consider resource availability and allocation

Output your analysis in a structured JSON format with clear risk assessments and confidence scores."""
    
    def _get_human_prompt(self) -> str:
        """Get the human prompt template"""
        return """Please assess the risk level and urgency for the following patient:

Patient Information:
- Age: {age}
- Gender: {gender}
- Chief Complaint: {chief_complaint}

Current Presentation:
- Symptoms: {symptoms}
- Vital Signs: {vital_signs}
- Medical History: {medical_history}
- Lab Results: {lab_results}
- Imaging: {imaging}

AI Analysis Results:
- Symptom Analysis: {symptom_analysis}
- Differential Diagnosis: {differential_diagnosis}

Please provide a comprehensive risk assessment including:
1. Overall risk score and level
2. Urgency classification
3. Risk factors and protective factors
4. Potential complications
5. Prognosis assessment
6. Follow-up requirements

Format your response as JSON with the following structure:
{{
    "risk_assessment": {{
        "overall_risk_score": 0.75,
        "risk_level": "high|medium|low",
        "urgency_level": "critical|urgent|routine|elective",
        "risk_factors": ["factor1", "factor2"],
        "protective_factors": ["factor1", "factor2"],
        "complications": ["complication1", "complication2"],
        "prognosis": "good|fair|poor|guarded"
    }},
    "urgency_assessment": {{
        "immediate_concerns": ["concern1", "concern2"],
        "time_sensitivity": "immediate|urgent|routine",
        "resource_requirements": ["resource1", "resource2"],
        "escalation_needed": true
    }},
    "outcome_prediction": {{
        "short_term_outcome": "good|fair|poor",
        "long_term_outcome": "good|fair|poor",
        "key_prognostic_factors": ["factor1", "factor2"],
        "intervention_impact": "high|medium|low"
    }},
    "monitoring_recommendations": {{
        "immediate_monitoring": ["parameter1", "parameter2"],
        "ongoing_monitoring": ["parameter1", "parameter2"],
        "follow_up_schedule": "description",
        "alert_criteria": ["criteria1", "criteria2"]
    }},
    "confidence_score": 0.90,
    "reasoning": "detailed explanation"
}}"""
    
    async def assess_risk(self, case: MedicalCase, agent_results: Dict[str, AgentResult]) -> AgentResult:
        """Assess patient risk and urgency"""
        logger.info(f"⚠️ Assessing risk for case {case.case_id}")
        
        start_time = time.time()
        
        try:
            # Prepare the input data
            symptoms_text = self._format_symptoms(case.symptoms)
            vital_signs_text = self._format_vital_signs(case.patient.vital_signs)
            medical_history_text = self._format_medical_history(case.patient.medical_history)
            lab_results_text = self._format_lab_results(case.lab_results)
            imaging_text = self._format_imaging_studies(case.imaging_studies)
            
            # Extract analysis results
            symptom_analysis = self._extract_analysis_result(agent_results.get("symptom_analysis", {}))
            differential_diagnosis = self._extract_analysis_result(agent_results.get("differential_diagnosis", {}))
            
            # Create the prompt
            prompt = self.prompt_template.format_messages(
                age=case.patient.age,
                gender=case.patient.gender.value,
                chief_complaint=case.chief_complaint,
                symptoms=symptoms_text,
                vital_signs=vital_signs_text,
                medical_history=medical_history_text,
                lab_results=lab_results_text,
                imaging=imaging_text,
                symptom_analysis=symptom_analysis,
                differential_diagnosis=differential_diagnosis
            )
            
            # Get AI response
            response = await self.model.ainvoke(prompt)
            
            # Parse the response
            assessment_result = self._parse_response(response.content)
            
            # Calculate confidence
            confidence = assessment_result.get("confidence_score", 0.5)
            
            # Determine if human review is needed
            requires_review = self._should_escalate(assessment_result, confidence)
            
            processing_time = time.time() - start_time
            
            result = AgentResult(
                agent_name="risk_assessment",
                status="completed",
                confidence=confidence,
                result={
                    "risk_assessment": assessment_result.get("risk_assessment", {}),
                    "urgency_assessment": assessment_result.get("urgency_assessment", {}),
                    "outcome_prediction": assessment_result.get("outcome_prediction", {}),
                    "monitoring_recommendations": assessment_result.get("monitoring_recommendations", {}),
                    "reasoning": assessment_result.get("reasoning", ""),
                    "requires_human_review": requires_review
                },
                processing_time=processing_time,
                recommendations=self._extract_recommendations(assessment_result)
            )
            
            logger.info(f"✅ Risk assessment completed in {processing_time:.2f}s (confidence: {confidence:.2f})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Risk assessment failed: {e}")
            processing_time = time.time() - start_time
            
            return AgentResult(
                agent_name="risk_assessment",
                status="error",
                confidence=0.0,
                result={"error": str(e)},
                processing_time=processing_time,
                errors=[str(e)]
            )
    
    def _extract_analysis_result(self, agent_result: AgentResult) -> str:
        """Extract analysis result text from agent result"""
        if not agent_result or not hasattr(agent_result, 'result'):
            return "No analysis available"
        
        result_data = agent_result.result
        if isinstance(result_data, dict):
            reasoning = result_data.get("reasoning", "")
            if reasoning:
                return reasoning[:200] + "..." if len(reasoning) > 200 else reasoning
        
        return "Analysis completed"
    
    def _format_symptoms(self, symptoms: List[Any]) -> str:
        """Format symptoms for the prompt"""
        if not symptoms:
            return "No specific symptoms reported"
        
        formatted = []
        for symptom in symptoms:
            symptom_text = f"- {symptom.name}"
            if symptom.severity:
                symptom_text += f" (Severity: {symptom.severity}/10)"
            formatted.append(symptom_text)
        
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
            formatted.append(study_text)
        
        return "\n".join(formatted)
    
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
            "risk_assessment": {
                "overall_risk_score": 0.5,
                "risk_level": "medium",
                "urgency_level": "routine",
                "risk_factors": ["general risk factors"],
                "protective_factors": [],
                "complications": ["potential complications"],
                "prognosis": "fair"
            },
            "urgency_assessment": {
                "immediate_concerns": [],
                "time_sensitivity": "routine",
                "resource_requirements": ["standard care"],
                "escalation_needed": False
            },
            "outcome_prediction": {
                "short_term_outcome": "fair",
                "long_term_outcome": "fair",
                "key_prognostic_factors": ["general factors"],
                "intervention_impact": "medium"
            },
            "monitoring_recommendations": {
                "immediate_monitoring": ["vital signs"],
                "ongoing_monitoring": ["symptoms"],
                "follow_up_schedule": "routine follow-up",
                "alert_criteria": ["deterioration"]
            },
            "confidence_score": 0.5,
            "reasoning": response[:500] + "..." if len(response) > 500 else response
        }
    
    def _should_escalate(self, assessment_result: Dict[str, Any], confidence: float) -> bool:
        """Determine if human review is needed"""
        # Check confidence threshold
        if confidence < self.confidence_threshold:
            return True
        
        # Check urgency level
        urgency_level = assessment_result.get("risk_assessment", {}).get("urgency_level", "routine")
        if urgency_level in ["critical", "urgent"]:
            return True
        
        # Check if escalation is needed
        escalation_needed = assessment_result.get("urgency_assessment", {}).get("escalation_needed", False)
        if escalation_needed:
            return True
        
        # Check for high risk score
        risk_score = assessment_result.get("risk_assessment", {}).get("overall_risk_score", 0.5)
        if risk_score > 0.8:
            return True
        
        return False
    
    def _extract_recommendations(self, assessment_result: Dict[str, Any]) -> List[str]:
        """Extract recommendations from assessment result"""
        recommendations = []
        
        # Extract monitoring recommendations
        monitoring = assessment_result.get("monitoring_recommendations", {})
        if isinstance(monitoring, dict):
            immediate_monitoring = monitoring.get("immediate_monitoring", [])
            ongoing_monitoring = monitoring.get("ongoing_monitoring", [])
            follow_up_schedule = monitoring.get("follow_up_schedule", "")
            
            recommendations.extend(immediate_monitoring)
            recommendations.extend(ongoing_monitoring)
            if follow_up_schedule:
                recommendations.append(f"Follow-up: {follow_up_schedule}")
        
        # Extract urgency recommendations
        urgency = assessment_result.get("urgency_assessment", {})
        if isinstance(urgency, dict):
            immediate_concerns = urgency.get("immediate_concerns", [])
            resource_requirements = urgency.get("resource_requirements", [])
            
            recommendations.extend(immediate_concerns)
            recommendations.extend(resource_requirements)
        
        return recommendations
