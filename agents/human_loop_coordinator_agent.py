"""
Human Loop Coordinator Agent
Human-in-the-Loop Medical Diagnosis Automation System
"""

import asyncio
import logging
import time
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import json

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from langchain.prompts import ChatPromptTemplate

from .medical_models import (
    MedicalCase, AgentResult, HumanReview, UrgencyLevel, 
    CaseStatus, ConfidenceLevel
)

logger = logging.getLogger(__name__)


class HumanLoopCoordinatorAgent:
    """AI agent for coordinating human-in-the-loop workflows"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the human loop coordinator agent"""
        self.config = config
        self.model = ChatOpenAI(
            model=config.get("model", "gpt-4"),
            temperature=config.get("temperature", 0.2),
            max_tokens=config.get("max_tokens", 1500),
            timeout=config.get("timeout", 25)
        )
        self.confidence_threshold = config.get("confidence_threshold", 0.7)
        
        # Initialize the prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", self._get_system_prompt()),
            ("human", self._get_human_prompt())
        ])
        
        # Expert specialties mapping
        self.specialty_mapping = {
            "cardiovascular": ["chest pain", "heart", "cardiac", "hypertension", "arrhythmia"],
            "neurological": ["headache", "seizure", "stroke", "neurological", "brain"],
            "oncology": ["cancer", "tumor", "malignancy", "oncology", "metastasis"],
            "pediatrics": ["child", "pediatric", "infant", "adolescent"],
            "emergency_medicine": ["emergency", "trauma", "critical", "urgent"],
            "internal_medicine": ["general", "internal", "systemic"],
            "radiology": ["imaging", "x-ray", "ct", "mri", "ultrasound"],
            "pathology": ["biopsy", "pathology", "histology", "cytology"]
        }
        
        logger.info("Initialized HumanLoopCoordinatorAgent")
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for human loop coordination"""
        return """You are an expert medical AI assistant specializing in human-in-the-loop coordination. Your role is to:

1. Determine when human medical expert review is needed
2. Identify the most appropriate medical specialty for case review
3. Assess urgency levels and prioritize cases
4. Coordinate expert assignment and workflow management
5. Collect and integrate human feedback for system improvement
6. Ensure patient safety through appropriate escalation

Key capabilities:
- Intelligent escalation decision making
- Expert specialty matching
- Workflow orchestration
- Feedback collection and integration
- Performance monitoring and optimization

Guidelines:
- Always prioritize patient safety and clinical accuracy
- Consider case complexity, confidence levels, and risk factors
- Match cases to appropriate medical specialties
- Ensure timely expert review for urgent cases
- Collect comprehensive feedback for system improvement
- Maintain audit trails for all human interactions

Output your analysis in a structured JSON format with clear escalation decisions, expert assignments, and workflow recommendations."""
    
    def _get_human_prompt(self) -> str:
        """Get the human prompt template"""
        return """Please analyze the following case and determine if human medical expert review is needed:

Case Information:
- Case ID: {case_id}
- Patient Age: {age}
- Patient Gender: {gender}
- Chief Complaint: {chief_complaint}

AI Analysis Results:
- Symptom Analysis Confidence: {symptom_confidence}
- Differential Diagnosis Confidence: {diagnosis_confidence}
- Risk Assessment: {risk_assessment}
- Primary Diagnosis: {primary_diagnosis}

Case Details:
- Symptoms: {symptoms}
- Medical History: {medical_history}
- Lab Results: {lab_results}
- Imaging: {imaging}

Risk Factors and Red Flags:
- Red Flags: {red_flags}
- Risk Level: {risk_level}
- Urgency Indicators: {urgency_indicators}

Please provide a comprehensive human loop coordination analysis including:
1. Escalation decision and rationale
2. Recommended medical specialty
3. Urgency assessment
4. Expert assignment criteria
5. Feedback collection strategy
6. Workflow recommendations

Format your response as JSON with the following structure:
{{
    "escalation_decision": {{
        "requires_human_review": true,
        "escalation_reason": "reason for escalation",
        "confidence_in_decision": 0.85,
        "urgency_level": "urgent|routine|critical"
    }},
    "expert_assignment": {{
        "recommended_specialty": "cardiology",
        "alternative_specialties": ["internal_medicine"],
        "expert_requirements": ["board_certified", "experience_with_condition"],
        "assignment_priority": "high|medium|low"
    }},
    "workflow_coordination": {{
        "review_timeline": "within_2_hours",
        "feedback_requirements": ["diagnosis_accuracy", "treatment_appropriateness"],
        "follow_up_needed": true,
        "communication_preferences": ["secure_messaging", "phone_call"]
    }},
    "risk_assessment": {{
        "patient_safety_concerns": ["concern1", "concern2"],
        "clinical_uncertainty": "high|medium|low",
        "potential_complications": ["complication1", "complication2"]
    }},
    "feedback_strategy": {{
        "feedback_types": ["diagnosis_accuracy", "treatment_appropriateness", "system_usefulness"],
        "learning_integration": true,
        "performance_tracking": true
    }},
    "recommendations": ["rec1", "rec2"]
}}"""
    
    async def coordinate_human_review(self, case: MedicalCase, agent_results: Dict[str, AgentResult]) -> AgentResult:
        """Coordinate human review workflow"""
        logger.info(f"👤 Coordinating human review for case {case.case_id}")
        
        start_time = time.time()
        
        try:
            # Extract confidence scores from agent results
            symptom_confidence = agent_results.get("symptom_analysis", {}).confidence or 0.0
            diagnosis_confidence = agent_results.get("differential_diagnosis", {}).confidence or 0.0
            
            # Prepare the input data
            symptoms_text = self._format_symptoms(case.symptoms)
            medical_history_text = self._format_medical_history(case.patient.medical_history)
            lab_results_text = self._format_lab_results(case.lab_results)
            imaging_text = self._format_imaging_studies(case.imaging_studies)
            
            # Extract risk assessment and red flags
            risk_assessment = self._extract_risk_assessment(agent_results)
            red_flags = self._extract_red_flags(agent_results)
            primary_diagnosis = self._extract_primary_diagnosis(agent_results)
            
            # Create the prompt
            prompt = self.prompt_template.format_messages(
                case_id=case.case_id,
                age=case.patient.age,
                gender=case.patient.gender.value,
                chief_complaint=case.chief_complaint,
                symptom_confidence=symptom_confidence,
                diagnosis_confidence=diagnosis_confidence,
                risk_assessment=risk_assessment,
                primary_diagnosis=primary_diagnosis,
                symptoms=symptoms_text,
                medical_history=medical_history_text,
                lab_results=lab_results_text,
                imaging=imaging_text,
                red_flags=", ".join(red_flags) if red_flags else "None identified",
                risk_level=self._assess_risk_level(agent_results),
                urgency_indicators=self._identify_urgency_indicators(case, agent_results)
            )
            
            # Get AI response
            response = await self.model.ainvoke(prompt)
            
            # Parse the response
            coordination_result = self._parse_response(response.content)
            
            # Determine if escalation is needed
            requires_review = coordination_result.get("escalation_decision", {}).get("requires_human_review", False)
            
            # Calculate confidence
            confidence = coordination_result.get("escalation_decision", {}).get("confidence_in_decision", 0.5)
            
            processing_time = time.time() - start_time
            
            result = AgentResult(
                agent_name="human_loop_coordinator",
                status="completed",
                confidence=confidence,
                result={
                    "escalation_decision": coordination_result.get("escalation_decision", {}),
                    "expert_assignment": coordination_result.get("expert_assignment", {}),
                    "workflow_coordination": coordination_result.get("workflow_coordination", {}),
                    "risk_assessment": coordination_result.get("risk_assessment", {}),
                    "feedback_strategy": coordination_result.get("feedback_strategy", {}),
                    "recommendations": coordination_result.get("recommendations", []),
                    "requires_human_review": requires_review
                },
                processing_time=processing_time,
                recommendations=coordination_result.get("recommendations", [])
            )
            
            logger.info(f"✅ Human loop coordination completed in {processing_time:.2f}s (escalation: {requires_review})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Human loop coordination failed: {e}")
            processing_time = time.time() - start_time
            
            return AgentResult(
                agent_name="human_loop_coordinator",
                status="error",
                confidence=0.0,
                result={"error": str(e)},
                processing_time=processing_time,
                errors=[str(e)]
            )
    
    def _extract_risk_assessment(self, agent_results: Dict[str, AgentResult]) -> str:
        """Extract risk assessment from agent results"""
        risk_result = agent_results.get("risk_assessment", {})
        if risk_result and hasattr(risk_result, 'result'):
            risk_data = risk_result.result
            if isinstance(risk_data, dict):
                return risk_data.get("overall_risk_score", "Unknown")
        return "Not assessed"
    
    def _extract_red_flags(self, agent_results: Dict[str, AgentResult]) -> List[str]:
        """Extract red flags from agent results"""
        red_flags = []
        
        # From symptom analysis
        symptom_result = agent_results.get("symptom_analysis", {})
        if symptom_result and hasattr(symptom_result, 'result'):
            symptom_data = symptom_result.result
            if isinstance(symptom_data, dict):
                red_flags.extend(symptom_data.get("red_flags", []))
        
        # From differential diagnosis
        diagnosis_result = agent_results.get("differential_diagnosis", {})
        if diagnosis_result and hasattr(diagnosis_result, 'result'):
            diagnosis_data = diagnosis_result.result
            if isinstance(diagnosis_data, dict):
                red_flags.extend(diagnosis_data.get("red_flags", []))
        
        return list(set(red_flags))  # Remove duplicates
    
    def _extract_primary_diagnosis(self, agent_results: Dict[str, AgentResult]) -> str:
        """Extract primary diagnosis from agent results"""
        diagnosis_result = agent_results.get("differential_diagnosis", {})
        if diagnosis_result and hasattr(diagnosis_result, 'result'):
            diagnosis_data = diagnosis_result.result
            if isinstance(diagnosis_data, dict):
                primary = diagnosis_data.get("primary_diagnosis", {})
                if isinstance(primary, dict):
                    return primary.get("name", "Unknown")
        return "Unknown"
    
    def _assess_risk_level(self, agent_results: Dict[str, AgentResult]) -> str:
        """Assess overall risk level"""
        risk_result = agent_results.get("risk_assessment", {})
        if risk_result and hasattr(risk_result, 'result'):
            risk_data = risk_result.result
            if isinstance(risk_data, dict):
                urgency = risk_data.get("urgency_level", "routine")
                return urgency
        return "routine"
    
    def _identify_urgency_indicators(self, case: MedicalCase, agent_results: Dict[str, AgentResult]) -> str:
        """Identify urgency indicators"""
        indicators = []
        
        # Check vital signs
        if case.patient.vital_signs:
            vitals = case.patient.vital_signs
            if vitals.heart_rate and (vitals.heart_rate < 50 or vitals.heart_rate > 120):
                indicators.append("abnormal_heart_rate")
            if vitals.blood_pressure_systolic and vitals.blood_pressure_systolic > 180:
                indicators.append("severe_hypertension")
            if vitals.oxygen_saturation and vitals.oxygen_saturation < 90:
                indicators.append("low_oxygen_saturation")
        
        # Check for critical lab values
        for lab in case.lab_results:
            if lab.critical:
                indicators.append("critical_lab_value")
        
        # Check red flags
        red_flags = self._extract_red_flags(agent_results)
        if red_flags:
            indicators.append("red_flags_present")
        
        return ", ".join(indicators) if indicators else "No urgency indicators"
    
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
            "escalation_decision": {
                "requires_human_review": True,
                "escalation_reason": "Unable to parse AI response",
                "confidence_in_decision": 0.5,
                "urgency_level": "routine"
            },
            "expert_assignment": {
                "recommended_specialty": "internal_medicine",
                "alternative_specialties": ["general_practice"],
                "expert_requirements": ["board_certified"],
                "assignment_priority": "medium"
            },
            "workflow_coordination": {
                "review_timeline": "within_24_hours",
                "feedback_requirements": ["diagnosis_accuracy"],
                "follow_up_needed": True,
                "communication_preferences": ["secure_messaging"]
            },
            "risk_assessment": {
                "patient_safety_concerns": ["clinical_uncertainty"],
                "clinical_uncertainty": "medium",
                "potential_complications": ["delayed_diagnosis"]
            },
            "feedback_strategy": {
                "feedback_types": ["diagnosis_accuracy", "system_usefulness"],
                "learning_integration": True,
                "performance_tracking": True
            },
            "recommendations": ["Human review recommended due to parsing error"]
        }
    
    async def determine_expert_specialty(self, case: MedicalCase, agent_results: Dict[str, AgentResult]) -> str:
        """Determine the most appropriate medical specialty for case review"""
        # Extract key information
        chief_complaint = case.chief_complaint.lower()
        symptoms = [s.name.lower() for s in case.symptoms]
        primary_diagnosis = self._extract_primary_diagnosis(agent_results).lower()
        
        # Combine all text for analysis
        all_text = f"{chief_complaint} {' '.join(symptoms)} {primary_diagnosis}"
        
        # Score each specialty
        specialty_scores = {}
        for specialty, keywords in self.specialty_mapping.items():
            score = sum(1 for keyword in keywords if keyword in all_text)
            specialty_scores[specialty] = score
        
        # Return the specialty with the highest score, or internal medicine as default
        if specialty_scores:
            best_specialty = max(specialty_scores, key=specialty_scores.get)
            if specialty_scores[best_specialty] > 0:
                return best_specialty
        
        return "internal_medicine"
    
    async def assess_escalation_urgency(self, case: MedicalCase, agent_results: Dict[str, AgentResult]) -> UrgencyLevel:
        """Assess the urgency level for human escalation"""
        # Check for critical indicators
        red_flags = self._extract_red_flags(agent_results)
        if red_flags:
            return UrgencyLevel.CRITICAL
        
        # Check vital signs
        if case.patient.vital_signs:
            vitals = case.patient.vital_signs
            if (vitals.heart_rate and (vitals.heart_rate < 50 or vitals.heart_rate > 120)) or \
               (vitals.blood_pressure_systolic and vitals.blood_pressure_systolic > 180) or \
               (vitals.oxygen_saturation and vitals.oxygen_saturation < 90):
                return UrgencyLevel.URGENT
        
        # Check for critical lab values
        for lab in case.lab_results:
            if lab.critical:
                return UrgencyLevel.URGENT
        
        # Check confidence levels
        symptom_confidence = agent_results.get("symptom_analysis", {}).confidence or 0.0
        diagnosis_confidence = agent_results.get("differential_diagnosis", {}).confidence or 0.0
        
        if symptom_confidence < 0.5 or diagnosis_confidence < 0.5:
            return UrgencyLevel.URGENT
        
        return UrgencyLevel.ROUTINE
    
    async def create_human_review_request(self, case: MedicalCase, coordination_result: Dict[str, Any]) -> Dict[str, Any]:
        """Create a human review request"""
        return {
            "case_id": case.case_id,
            "patient_info": {
                "age": case.patient.age,
                "gender": case.patient.gender.value,
                "chief_complaint": case.chief_complaint
            },
            "escalation_info": coordination_result.get("escalation_decision", {}),
            "expert_assignment": coordination_result.get("expert_assignment", {}),
            "workflow_coordination": coordination_result.get("workflow_coordination", {}),
            "risk_assessment": coordination_result.get("risk_assessment", {}),
            "created_at": datetime.now().isoformat(),
            "status": "pending_review"
        }
    
    async def process_human_feedback(self, feedback: HumanReview) -> Dict[str, Any]:
        """Process human feedback and integrate learning"""
        return {
            "feedback_id": feedback.review_id,
            "case_id": feedback.case_id,
            "reviewer_specialty": feedback.reviewer_specialty,
            "diagnosis_agreement": feedback.diagnosis_agreement,
            "diagnosis_accuracy": feedback.diagnosis_accuracy,
            "treatment_appropriateness": feedback.treatment_appropriateness,
            "system_usefulness": feedback.system_usefulness,
            "feedback_comments": feedback.feedback_comments,
            "learning_integration": {
                "model_update_needed": not feedback.diagnosis_agreement,
                "confidence_adjustment": feedback.diagnosis_accuracy,
                "system_improvement_areas": self._identify_improvement_areas(feedback)
            },
            "processed_at": datetime.now().isoformat()
        }
    
    def _identify_improvement_areas(self, feedback: HumanReview) -> List[str]:
        """Identify areas for system improvement based on feedback"""
        improvement_areas = []
        
        if not feedback.diagnosis_agreement:
            improvement_areas.append("diagnosis_accuracy")
        
        if feedback.diagnosis_accuracy and feedback.diagnosis_accuracy < 0.7:
            improvement_areas.append("confidence_calibration")
        
        if feedback.treatment_appropriateness and feedback.treatment_appropriateness < 0.7:
            improvement_areas.append("treatment_recommendations")
        
        if feedback.system_usefulness and feedback.system_usefulness < 0.7:
            improvement_areas.append("user_interface")
        
        return improvement_areas
