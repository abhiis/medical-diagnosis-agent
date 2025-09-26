"""
Treatment Recommendation Agent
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

from .medical_models import TreatmentRecommendation, MedicalCase, AgentResult

logger = logging.getLogger(__name__)


class TreatmentRecommendationAgent:
    """AI agent for recommending evidence-based treatments"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the treatment recommendation agent"""
        self.config = config
        self.model = ChatOpenAI(
            model=config.get("model", "gpt-4"),
            temperature=config.get("temperature", 0.1),
            max_tokens=config.get("max_tokens", 2000),
            timeout=config.get("timeout", 40)
        )
        self.confidence_threshold = config.get("confidence_threshold", 0.8)
        
        # Initialize the prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", self._get_system_prompt()),
            ("human", self._get_human_prompt())
        ])
        
        logger.info("Initialized TreatmentRecommendationAgent")
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for treatment recommendations"""
        return """You are an expert medical AI assistant specializing in evidence-based treatment recommendations. Your role is to:

1. Provide evidence-based treatment recommendations with high clinical accuracy
2. Consider patient-specific factors and contraindications
3. Recommend appropriate dosages and administration schedules
4. Identify potential drug interactions and side effects
5. Suggest monitoring requirements and follow-up care
6. Provide alternative treatment options when appropriate

Key capabilities:
- Evidence-based treatment guidelines integration
- Drug interaction checking and contraindication screening
- Personalized dosing recommendations
- Side effect and monitoring guidance
- Alternative treatment options
- Cost-effectiveness considerations

Guidelines:
- Always consider the patient's age, weight, medical history, and allergies
- Use evidence-based treatment guidelines and protocols
- Check for drug interactions and contraindications
- Provide appropriate dosing based on patient factors
- Include monitoring requirements and follow-up care
- Consider patient preferences and quality of life

Output your analysis in a structured JSON format with clear treatment recommendations and confidence scores."""
    
    def _get_human_prompt(self) -> str:
        """Get the human prompt template"""
        return """Please provide evidence-based treatment recommendations for the following case:

Patient Information:
- Age: {age}
- Gender: {gender}
- Weight: {weight}
- Chief Complaint: {chief_complaint}

Current Presentation:
- Primary Diagnosis: {primary_diagnosis}
- Symptoms: {symptoms}
- Medical History: {medical_history}
- Current Medications: {current_medications}
- Allergies: {allergies}
- Lab Results: {lab_results}

Risk Assessment:
- Risk Level: {risk_level}
- Urgency: {urgency}

Please provide comprehensive treatment recommendations including:
1. Primary treatment recommendations
2. Alternative treatment options
3. Dosage and administration details
4. Monitoring requirements
5. Follow-up care
6. Patient education points

Format your response as JSON with the following structure:
{{
    "treatment_recommendations": [
        {{
            "treatment_type": "medication|procedure|lifestyle|monitoring",
            "name": "Treatment Name",
            "description": "Treatment description",
            "dosage": "Dosage information",
            "frequency": "Administration frequency",
            "duration": "Treatment duration",
            "route": "oral|intravenous|topical|inhalation",
            "priority": "primary|secondary|alternative"
        }}
    ],
    "contraindications": [
        {{
            "treatment": "Treatment Name",
            "contraindication": "Reason for contraindication",
            "severity": "absolute|relative",
            "alternative": "Alternative treatment"
        }}
    ],
    "drug_interactions": [
        {{
            "drug1": "Drug Name 1",
            "drug2": "Drug Name 2",
            "interaction": "Description of interaction",
            "severity": "major|moderate|minor",
            "recommendation": "Management recommendation"
        }}
    ],
    "monitoring_requirements": [
        {{
            "parameter": "Parameter to monitor",
            "frequency": "Monitoring frequency",
            "duration": "Monitoring duration",
            "alert_criteria": "When to alert healthcare provider"
        }}
    ],
    "patient_education": [
        {{
            "topic": "Education topic",
            "content": "Educational content",
            "importance": "high|medium|low"
        }}
    ],
    "follow_up_care": {{
        "schedule": "Follow-up schedule",
        "goals": ["goal1", "goal2"],
        "success_metrics": ["metric1", "metric2"],
        "escalation_criteria": ["criteria1", "criteria2"]
    }},
    "confidence_score": 0.85,
    "reasoning": "detailed explanation"
}}"""
    
    async def recommend_treatments(self, case: MedicalCase, agent_results: Dict[str, AgentResult]) -> AgentResult:
        """Recommend evidence-based treatments"""
        logger.info(f"💊 Recommending treatments for case {case.case_id}")
        
        start_time = time.time()
        
        try:
            # Extract information from agent results
            primary_diagnosis = self._extract_primary_diagnosis(agent_results)
            risk_level = self._extract_risk_level(agent_results)
            urgency = self._extract_urgency(agent_results)
            
            # Prepare the input data
            symptoms_text = self._format_symptoms(case.symptoms)
            medical_history_text = self._format_medical_history(case.patient.medical_history)
            current_medications = self._format_medications(case.patient.medical_history)
            allergies = self._format_allergies(case.patient.medical_history)
            lab_results_text = self._format_lab_results(case.lab_results)
            
            # Get patient weight (estimate if not available)
            weight = self._get_patient_weight(case)
            
            # Create the prompt
            prompt = self.prompt_template.format_messages(
                age=case.patient.age,
                gender=case.patient.gender.value,
                weight=weight,
                chief_complaint=case.chief_complaint,
                primary_diagnosis=primary_diagnosis,
                symptoms=symptoms_text,
                medical_history=medical_history_text,
                current_medications=current_medications,
                allergies=allergies,
                lab_results=lab_results_text,
                risk_level=risk_level,
                urgency=urgency
            )
            
            # Get AI response
            response = await self.model.ainvoke(prompt)
            
            # Parse the response
            treatment_result = self._parse_response(response.content)
            
            # Create structured treatment objects
            treatment_recommendations = self._create_treatment_objects(treatment_result)
            
            # Calculate confidence
            confidence = treatment_result.get("confidence_score", 0.5)
            
            # Determine if human review is needed
            requires_review = self._should_escalate(treatment_result, confidence)
            
            processing_time = time.time() - start_time
            
            result = AgentResult(
                agent_name="treatment_recommendation",
                status="completed",
                confidence=confidence,
                result={
                    "treatment_recommendations": treatment_recommendations,
                    "contraindications": treatment_result.get("contraindications", []),
                    "drug_interactions": treatment_result.get("drug_interactions", []),
                    "monitoring_requirements": treatment_result.get("monitoring_requirements", []),
                    "patient_education": treatment_result.get("patient_education", []),
                    "follow_up_care": treatment_result.get("follow_up_care", {}),
                    "reasoning": treatment_result.get("reasoning", ""),
                    "requires_human_review": requires_review
                },
                processing_time=processing_time,
                recommendations=self._extract_recommendations(treatment_result)
            )
            
            logger.info(f"✅ Treatment recommendations completed in {processing_time:.2f}s (confidence: {confidence:.2f})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Treatment recommendations failed: {e}")
            processing_time = time.time() - start_time
            
            return AgentResult(
                agent_name="treatment_recommendation",
                status="error",
                confidence=0.0,
                result={"error": str(e)},
                processing_time=processing_time,
                errors=[str(e)]
            )
    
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
    
    def _extract_risk_level(self, agent_results: Dict[str, AgentResult]) -> str:
        """Extract risk level from agent results"""
        risk_result = agent_results.get("risk_assessment", {})
        if risk_result and hasattr(risk_result, 'result'):
            risk_data = risk_result.result
            if isinstance(risk_data, dict):
                risk_assessment = risk_data.get("risk_assessment", {})
                if isinstance(risk_assessment, dict):
                    return risk_assessment.get("risk_level", "medium")
        return "medium"
    
    def _extract_urgency(self, agent_results: Dict[str, AgentResult]) -> str:
        """Extract urgency from agent results"""
        risk_result = agent_results.get("risk_assessment", {})
        if risk_result and hasattr(risk_result, 'result'):
            risk_data = risk_result.result
            if isinstance(risk_data, dict):
                risk_assessment = risk_data.get("risk_assessment", {})
                if isinstance(risk_assessment, dict):
                    return risk_assessment.get("urgency_level", "routine")
        return "routine"
    
    def _get_patient_weight(self, case: MedicalCase) -> str:
        """Get patient weight or estimate"""
        if case.patient.vital_signs and case.patient.vital_signs.weight:
            return f"{case.patient.vital_signs.weight} kg"
        
        # Estimate based on age and gender
        if case.patient.gender.value == "M":
            if case.patient.age < 18:
                return "50 kg (estimated)"
            elif case.patient.age < 65:
                return "75 kg (estimated)"
            else:
                return "70 kg (estimated)"
        else:
            if case.patient.age < 18:
                return "45 kg (estimated)"
            elif case.patient.age < 65:
                return "65 kg (estimated)"
            else:
                return "60 kg (estimated)"
    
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
        if medical_history.surgical_history:
            history_parts.append(f"Surgical History: {', '.join(medical_history.surgical_history)}")
        
        return "\n".join(history_parts) if history_parts else "No significant medical history"
    
    def _format_medications(self, medical_history: Optional[Any]) -> str:
        """Format current medications for the prompt"""
        if not medical_history or not medical_history.medications:
            return "No current medications"
        
        return ", ".join(medical_history.medications)
    
    def _format_allergies(self, medical_history: Optional[Any]) -> str:
        """Format allergies for the prompt"""
        if not medical_history or not medical_history.allergies:
            return "No known allergies"
        
        return ", ".join(medical_history.allergies)
    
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
    
    def _create_treatment_objects(self, treatment_result: Dict[str, Any]) -> List[TreatmentRecommendation]:
        """Create structured TreatmentRecommendation objects"""
        treatments = []
        
        treatment_list = treatment_result.get("treatment_recommendations", [])
        
        for treatment_data in treatment_list:
            treatment = TreatmentRecommendation(
                treatment_type=treatment_data.get("treatment_type", "medication"),
                name=treatment_data.get("name", "Unknown Treatment"),
                description=treatment_data.get("description", ""),
                dosage=treatment_data.get("dosage", ""),
                frequency=treatment_data.get("frequency", ""),
                duration=treatment_data.get("duration", ""),
                contraindications=treatment_result.get("contraindications", []),
                side_effects=[],  # Would be extracted from treatment data
                monitoring=treatment_result.get("monitoring_requirements", []),
                confidence=0.8  # Default confidence
            )
            treatments.append(treatment)
        
        return treatments
    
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
            "treatment_recommendations": [
                {
                    "treatment_type": "medication",
                    "name": "General Treatment",
                    "description": "Standard treatment approach",
                    "dosage": "As prescribed",
                    "frequency": "As directed",
                    "duration": "As needed",
                    "route": "oral",
                    "priority": "primary"
                }
            ],
            "contraindications": [],
            "drug_interactions": [],
            "monitoring_requirements": [
                {
                    "parameter": "symptoms",
                    "frequency": "daily",
                    "duration": "treatment duration",
                    "alert_criteria": "worsening symptoms"
                }
            ],
            "patient_education": [
                {
                    "topic": "treatment compliance",
                    "content": "Follow treatment plan as prescribed",
                    "importance": "high"
                }
            ],
            "follow_up_care": {
                "schedule": "routine follow-up",
                "goals": ["symptom improvement"],
                "success_metrics": ["symptom resolution"],
                "escalation_criteria": ["treatment failure"]
            },
            "confidence_score": 0.5,
            "reasoning": response[:500] + "..." if len(response) > 500 else response
        }
    
    def _should_escalate(self, treatment_result: Dict[str, Any], confidence: float) -> bool:
        """Determine if human review is needed"""
        # Check confidence threshold
        if confidence < self.confidence_threshold:
            return True
        
        # Check for contraindications
        contraindications = treatment_result.get("contraindications", [])
        absolute_contraindications = [c for c in contraindications if c.get("severity") == "absolute"]
        if absolute_contraindications:
            return True
        
        # Check for major drug interactions
        drug_interactions = treatment_result.get("drug_interactions", [])
        major_interactions = [i for i in drug_interactions if i.get("severity") == "major"]
        if major_interactions:
            return True
        
        return False
    
    def _extract_recommendations(self, treatment_result: Dict[str, Any]) -> List[str]:
        """Extract recommendations from treatment result"""
        recommendations = []
        
        # Extract monitoring recommendations
        monitoring = treatment_result.get("monitoring_requirements", [])
        for monitor in monitoring:
            if isinstance(monitor, dict):
                parameter = monitor.get("parameter", "")
                frequency = monitor.get("frequency", "")
                if parameter and frequency:
                    recommendations.append(f"Monitor {parameter} {frequency}")
        
        # Extract patient education
        education = treatment_result.get("patient_education", [])
        for edu in education:
            if isinstance(edu, dict):
                topic = edu.get("topic", "")
                if topic:
                    recommendations.append(f"Patient education: {topic}")
        
        # Extract follow-up care
        follow_up = treatment_result.get("follow_up_care", {})
        if isinstance(follow_up, dict):
            schedule = follow_up.get("schedule", "")
            if schedule:
                recommendations.append(f"Follow-up: {schedule}")
        
        return recommendations
