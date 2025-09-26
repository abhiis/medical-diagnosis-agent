"""
Medical History Agent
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

from .medical_models import MedicalHistory, Patient, MedicalCase, AgentResult

logger = logging.getLogger(__name__)


class MedicalHistoryAgent:
    """AI agent for analyzing patient medical history"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the medical history agent"""
        self.config = config
        self.model = ChatOpenAI(
            model=config.get("model", "gpt-4"),
            temperature=config.get("temperature", 0.1),
            max_tokens=config.get("max_tokens", 2000),
            timeout=config.get("timeout", 45)
        )
        self.confidence_threshold = config.get("confidence_threshold", 0.8)
        
        # Initialize the prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", self._get_system_prompt()),
            ("human", self._get_human_prompt())
        ])
        
        logger.info("Initialized MedicalHistoryAgent")
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for medical history analysis"""
        return """You are an expert medical AI assistant specializing in medical history analysis. Your role is to:

1. Analyze comprehensive patient medical history with clinical relevance
2. Identify relevant patterns and risk factors from past medical conditions
3. Assess family history significance and genetic predispositions
4. Evaluate medication history and potential interactions
5. Identify social factors that may impact current presentation
6. Correlate historical information with current symptoms

Key capabilities:
- Temporal analysis of medical conditions
- Risk factor identification and stratification
- Family history assessment and genetic considerations
- Medication interaction analysis
- Social history impact assessment
- Historical pattern recognition

Guidelines:
- Consider the patient's age, gender, and demographic factors
- Analyze temporal relationships between conditions
- Identify modifiable and non-modifiable risk factors
- Consider family history significance
- Assess medication compliance and interactions
- Evaluate social determinants of health

Output your analysis in a structured JSON format with clear reasoning and confidence scores."""
    
    def _get_human_prompt(self) -> str:
        """Get the human prompt template"""
        return """Please analyze the following patient's medical history:

Patient Information:
- Age: {age}
- Gender: {gender}
- Current Chief Complaint: {chief_complaint}

Medical History:
- Past Medical History: {past_medical_history}
- Surgical History: {surgical_history}
- Family History: {family_history}
- Current Medications: {medications}
- Allergies: {allergies}
- Social History: {social_history}
- Immunizations: {immunizations}

Current Symptoms:
{symptoms}

Please provide a comprehensive medical history analysis including:
1. Relevant past conditions and their significance
2. Risk factor assessment
3. Family history implications
4. Medication analysis and interactions
5. Social factors impact
6. Historical pattern recognition
7. Confidence assessment

Format your response as JSON with the following structure:
{{
    "medical_history_analysis": {{
        "relevant_conditions": ["condition1", "condition2"],
        "risk_factors": ["factor1", "factor2"],
        "temporal_patterns": "description of patterns",
        "significance_assessment": "high|medium|low"
    }},
    "family_history_analysis": {{
        "genetic_predispositions": ["predisposition1", "predisposition2"],
        "inherited_conditions": ["condition1", "condition2"],
        "family_patterns": "description of patterns",
        "clinical_significance": "high|medium|low"
    }},
    "medication_analysis": {{
        "current_medications": ["med1", "med2"],
        "potential_interactions": ["interaction1", "interaction2"],
        "compliance_indicators": ["indicator1", "indicator2"],
        "therapeutic_adequacy": "adequate|inadequate|unknown"
    }},
    "social_factors": {{
        "lifestyle_factors": ["factor1", "factor2"],
        "environmental_factors": ["factor1", "factor2"],
        "socioeconomic_impact": "high|medium|low",
        "health_behavior_assessment": "description"
    }},
    "pattern_recognition": {{
        "historical_patterns": ["pattern1", "pattern2"],
        "disease_progression": "description",
        "recurrence_risk": "high|medium|low",
        "prognostic_factors": ["factor1", "factor2"]
    }},
    "confidence_score": 0.85,
    "recommendations": ["rec1", "rec2"],
    "reasoning": "detailed explanation"
}}"""
    
    async def analyze_medical_history(self, case: MedicalCase) -> AgentResult:
        """Analyze patient medical history"""
        logger.info(f"📋 Analyzing medical history for case {case.case_id}")
        
        start_time = time.time()
        
        try:
            # Prepare the input data
            medical_history = case.patient.medical_history
            symptoms_text = self._format_symptoms(case.symptoms)
            
            # Create the prompt
            prompt = self.prompt_template.format_messages(
                age=case.patient.age,
                gender=case.patient.gender.value,
                chief_complaint=case.chief_complaint,
                past_medical_history=self._format_list(medical_history.past_medical_history if medical_history else []),
                surgical_history=self._format_list(medical_history.surgical_history if medical_history else []),
                family_history=self._format_list(medical_history.family_history if medical_history else []),
                medications=self._format_list(medical_history.medications if medical_history else []),
                allergies=self._format_list(medical_history.allergies if medical_history else []),
                social_history=self._format_social_history(medical_history.social_history if medical_history else {}),
                immunizations=self._format_list(medical_history.immunizations if medical_history else []),
                symptoms=symptoms_text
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
                agent_name="medical_history",
                status="completed",
                confidence=confidence,
                result={
                    "medical_history_analysis": analysis_result.get("medical_history_analysis", {}),
                    "family_history_analysis": analysis_result.get("family_history_analysis", {}),
                    "medication_analysis": analysis_result.get("medication_analysis", {}),
                    "social_factors": analysis_result.get("social_factors", {}),
                    "pattern_recognition": analysis_result.get("pattern_recognition", {}),
                    "recommendations": analysis_result.get("recommendations", []),
                    "reasoning": analysis_result.get("reasoning", ""),
                    "requires_human_review": requires_review
                },
                processing_time=processing_time,
                recommendations=analysis_result.get("recommendations", [])
            )
            
            logger.info(f"✅ Medical history analysis completed in {processing_time:.2f}s (confidence: {confidence:.2f})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Medical history analysis failed: {e}")
            processing_time = time.time() - start_time
            
            return AgentResult(
                agent_name="medical_history",
                status="error",
                confidence=0.0,
                result={"error": str(e)},
                processing_time=processing_time,
                errors=[str(e)]
            )
    
    def _format_list(self, items: List[str]) -> str:
        """Format a list of items for the prompt"""
        if not items:
            return "None reported"
        return ", ".join(items)
    
    def _format_social_history(self, social_history: Dict[str, Any]) -> str:
        """Format social history for the prompt"""
        if not social_history:
            return "No social history available"
        
        formatted = []
        for key, value in social_history.items():
            formatted.append(f"{key}: {value}")
        
        return "; ".join(formatted)
    
    def _format_symptoms(self, symptoms: List[Any]) -> str:
        """Format symptoms for the prompt"""
        if not symptoms:
            return "No specific symptoms reported"
        
        formatted = []
        for symptom in symptoms:
            symptom_text = f"- {symptom.name}"
            if symptom.description:
                symptom_text += f": {symptom.description}"
            formatted.append(symptom_text)
        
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
            "medical_history_analysis": {
                "relevant_conditions": ["general medical history"],
                "risk_factors": ["age-related factors"],
                "temporal_patterns": "not specified",
                "significance_assessment": "medium"
            },
            "family_history_analysis": {
                "genetic_predispositions": [],
                "inherited_conditions": [],
                "family_patterns": "not specified",
                "clinical_significance": "low"
            },
            "medication_analysis": {
                "current_medications": [],
                "potential_interactions": [],
                "compliance_indicators": [],
                "therapeutic_adequacy": "unknown"
            },
            "social_factors": {
                "lifestyle_factors": [],
                "environmental_factors": [],
                "socioeconomic_impact": "unknown",
                "health_behavior_assessment": "not assessed"
            },
            "pattern_recognition": {
                "historical_patterns": ["general pattern"],
                "disease_progression": "not specified",
                "recurrence_risk": "unknown",
                "prognostic_factors": []
            },
            "confidence_score": 0.5,
            "recommendations": ["Further history assessment needed"],
            "reasoning": response[:500] + "..." if len(response) > 500 else response
        }
    
    def _should_escalate(self, analysis_result: Dict[str, Any], confidence: float) -> bool:
        """Determine if human review is needed"""
        # Check confidence threshold
        if confidence < self.confidence_threshold:
            return True
        
        # Check for high significance findings
        medical_significance = analysis_result.get("medical_history_analysis", {}).get("significance_assessment", "low")
        family_significance = analysis_result.get("family_history_analysis", {}).get("clinical_significance", "low")
        
        if medical_significance == "high" or family_significance == "high":
            return True
        
        # Check for complex medication interactions
        interactions = analysis_result.get("medication_analysis", {}).get("potential_interactions", [])
        if len(interactions) > 2:
            return True
        
        return False
