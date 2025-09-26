"""
Symptom Analysis Agent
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
from langchain.output_parsers import PydanticOutputParser

from .medical_models import Symptom, Patient, MedicalCase, AgentResult, ConfidenceLevel

logger = logging.getLogger(__name__)


class SymptomAnalysisAgent:
    """AI agent for analyzing patient symptoms and identifying patterns"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the symptom analysis agent"""
        self.config = config
        self.model = ChatOpenAI(
            model=config.get("model", "gpt-4"),
            temperature=config.get("temperature", 0.1),
            max_tokens=config.get("max_tokens", 1500),
            timeout=config.get("timeout", 30)
        )
        self.confidence_threshold = config.get("confidence_threshold", 0.7)
        
        # Initialize the prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", self._get_system_prompt()),
            ("human", self._get_human_prompt())
        ])
        
        logger.info("Initialized SymptomAnalysisAgent")
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for symptom analysis"""
        return """You are an expert medical AI assistant specializing in symptom analysis and pattern recognition. Your role is to:

1. Analyze patient symptoms with high accuracy and clinical relevance
2. Identify symptom patterns and clusters that may indicate specific conditions
3. Assess symptom severity and temporal relationships
4. Provide confidence scores for your analysis
5. Identify red flag symptoms that require immediate attention

Key capabilities:
- Symptom clustering and categorization
- Severity assessment using standardized scales
- Temporal analysis (onset, duration, frequency)
- Pattern recognition for differential diagnosis
- Risk stratification based on symptoms

Guidelines:
- Always consider the patient's age, gender, and medical history
- Be thorough but concise in your analysis
- Provide clear confidence scores
- Flag any symptoms that suggest urgent or emergency conditions
- Consider both common and rare conditions
- Maintain clinical accuracy and evidence-based reasoning

Output your analysis in a structured JSON format with clear reasoning and confidence scores."""
    
    def _get_human_prompt(self) -> str:
        """Get the human prompt template"""
        return """Please analyze the following patient symptoms:

Patient Information:
- Age: {age}
- Gender: {gender}
- Chief Complaint: {chief_complaint}

Symptoms:
{symptoms}

Medical History:
{medical_history}

Vital Signs:
{vital_signs}

Please provide a comprehensive symptom analysis including:
1. Symptom clustering and categorization
2. Severity assessment
3. Temporal analysis
4. Pattern recognition
5. Risk assessment
6. Confidence score
7. Recommendations for further evaluation

Format your response as JSON with the following structure:
{{
    "symptom_analysis": {{
        "clusters": ["cluster1", "cluster2"],
        "severity_assessment": "mild|moderate|severe",
        "temporal_patterns": "description",
        "red_flags": ["flag1", "flag2"],
        "risk_level": "low|medium|high|critical"
    }},
    "pattern_recognition": {{
        "identified_patterns": ["pattern1", "pattern2"],
        "differential_considerations": ["condition1", "condition2"],
        "supporting_evidence": ["evidence1", "evidence2"]
    }},
    "confidence_score": 0.85,
    "recommendations": ["rec1", "rec2"],
    "reasoning": "detailed explanation"
}}"""
    
    async def analyze_symptoms(self, case: MedicalCase) -> AgentResult:
        """Analyze patient symptoms and return structured results"""
        logger.info(f"🔍 Analyzing symptoms for case {case.case_id}")
        
        start_time = time.time()
        
        try:
            # Prepare the input data
            symptoms_text = self._format_symptoms(case.symptoms)
            medical_history_text = self._format_medical_history(case.patient.medical_history)
            vital_signs_text = self._format_vital_signs(case.patient.vital_signs)
            
            # Create the prompt
            prompt = self.prompt_template.format_messages(
                age=case.patient.age,
                gender=case.patient.gender.value,
                chief_complaint=case.chief_complaint,
                symptoms=symptoms_text,
                medical_history=medical_history_text,
                vital_signs=vital_signs_text
            )
            
            # Get AI response
            response = await self.model.ainvoke(prompt)
            
            # Parse the response
            analysis_result = self._parse_response(response.content)
            
            # Calculate confidence
            confidence = analysis_result.get("confidence_score", 0.5)
            
            # Determine if human review is needed
            requires_review = self._should_escalate(analysis_result, confidence)
            
            processing_time = time.time() - start_time
            
            result = AgentResult(
                agent_name="symptom_analysis",
                status="completed",
                confidence=confidence,
                result={
                    "symptom_analysis": analysis_result.get("symptom_analysis", {}),
                    "pattern_recognition": analysis_result.get("pattern_recognition", {}),
                    "recommendations": analysis_result.get("recommendations", []),
                    "reasoning": analysis_result.get("reasoning", ""),
                    "requires_human_review": requires_review
                },
                processing_time=processing_time,
                recommendations=analysis_result.get("recommendations", [])
            )
            
            logger.info(f"✅ Symptom analysis completed in {processing_time:.2f}s (confidence: {confidence:.2f})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Symptom analysis failed: {e}")
            processing_time = time.time() - start_time
            
            return AgentResult(
                agent_name="symptom_analysis",
                status="error",
                confidence=0.0,
                result={"error": str(e)},
                processing_time=processing_time,
                errors=[str(e)]
            )
    
    def _format_symptoms(self, symptoms: List[Symptom]) -> str:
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
            if symptom.duration:
                symptom_text += f" (Duration: {symptom.duration})"
            if symptom.onset:
                symptom_text += f" (Onset: {symptom.onset})"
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
        if medical_history.family_history:
            history_parts.append(f"Family History: {', '.join(medical_history.family_history)}")
        
        return "\n".join(history_parts) if history_parts else "No significant medical history"
    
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
            "symptom_analysis": {
                "clusters": ["general"],
                "severity_assessment": "moderate",
                "temporal_patterns": "not specified",
                "red_flags": [],
                "risk_level": "medium"
            },
            "pattern_recognition": {
                "identified_patterns": ["symptom pattern"],
                "differential_considerations": ["multiple conditions possible"],
                "supporting_evidence": ["symptom presentation"]
            },
            "confidence_score": 0.5,
            "recommendations": ["further evaluation needed"],
            "reasoning": response[:500] + "..." if len(response) > 500 else response
        }
    
    def _should_escalate(self, analysis_result: Dict[str, Any], confidence: float) -> bool:
        """Determine if human review is needed"""
        # Check confidence threshold
        if confidence < self.confidence_threshold:
            return True
        
        # Check for red flags
        red_flags = analysis_result.get("symptom_analysis", {}).get("red_flags", [])
        if red_flags:
            return True
        
        # Check risk level
        risk_level = analysis_result.get("symptom_analysis", {}).get("risk_level", "medium")
        if risk_level in ["high", "critical"]:
            return True
        
        return False
    
    async def get_symptom_clusters(self, symptoms: List[Symptom]) -> List[str]:
        """Identify symptom clusters"""
        if not symptoms:
            return []
        
        # Simple clustering based on symptom categories
        clusters = []
        symptom_names = [s.name.lower() for s in symptoms]
        
        # Define symptom categories
        categories = {
            "cardiovascular": ["chest pain", "shortness of breath", "palpitations", "dizziness"],
            "gastrointestinal": ["nausea", "vomiting", "abdominal pain", "diarrhea", "constipation"],
            "neurological": ["headache", "dizziness", "confusion", "seizure", "weakness"],
            "respiratory": ["cough", "shortness of breath", "wheezing", "chest pain"],
            "musculoskeletal": ["joint pain", "back pain", "muscle pain", "stiffness"],
            "dermatological": ["rash", "itching", "skin changes", "lesions"],
            "genitourinary": ["urinary symptoms", "pelvic pain", "urinary frequency"],
            "endocrine": ["fatigue", "weight changes", "thirst", "urinary frequency"]
        }
        
        for category, keywords in categories.items():
            if any(keyword in " ".join(symptom_names) for keyword in keywords):
                clusters.append(category)
        
        return clusters if clusters else ["general"]
    
    async def assess_symptom_severity(self, symptoms: List[Symptom]) -> str:
        """Assess overall symptom severity"""
        if not symptoms:
            return "mild"
        
        # Calculate average severity
        severities = [s.severity for s in symptoms if s.severity is not None]
        if not severities:
            return "moderate"
        
        avg_severity = sum(severities) / len(severities)
        
        if avg_severity <= 3:
            return "mild"
        elif avg_severity <= 6:
            return "moderate"
        elif avg_severity <= 8:
            return "severe"
        else:
            return "critical"
    
    async def identify_red_flags(self, case: MedicalCase) -> List[str]:
        """Identify red flag symptoms that require immediate attention"""
        red_flags = []
        
        # Check symptoms for red flags
        for symptom in case.symptoms:
            symptom_name = symptom.name.lower()
            
            # Critical symptoms
            if any(keyword in symptom_name for keyword in ["chest pain", "severe headache", "difficulty breathing"]):
                red_flags.append(f"Critical symptom: {symptom.name}")
            
            # High severity symptoms
            if symptom.severity and symptom.severity >= 8:
                red_flags.append(f"High severity symptom: {symptom.name} (severity: {symptom.severity})")
        
        # Check vital signs for red flags
        if case.patient.vital_signs:
            vitals = case.patient.vital_signs
            
            if vitals.heart_rate and (vitals.heart_rate < 50 or vitals.heart_rate > 120):
                red_flags.append(f"Abnormal heart rate: {vitals.heart_rate} BPM")
            
            if vitals.blood_pressure_systolic and vitals.blood_pressure_systolic > 180:
                red_flags.append(f"Severe hypertension: {vitals.blood_pressure_systolic} mmHg")
            
            if vitals.oxygen_saturation and vitals.oxygen_saturation < 90:
                red_flags.append(f"Low oxygen saturation: {vitals.oxygen_saturation}%")
        
        return red_flags
