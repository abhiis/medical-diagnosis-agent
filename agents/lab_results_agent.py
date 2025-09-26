"""
Lab Results Agent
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

from .medical_models import LabResult, MedicalCase, AgentResult

logger = logging.getLogger(__name__)


class LabResultsAgent:
    """AI agent for analyzing laboratory results"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the lab results agent"""
        self.config = config
        self.model = ChatOpenAI(
            model=config.get("model", "gpt-4"),
            temperature=config.get("temperature", 0.05),
            max_tokens=config.get("max_tokens", 1000),
            timeout=config.get("timeout", 20)
        )
        self.confidence_threshold = config.get("confidence_threshold", 0.9)
        
        # Initialize the prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", self._get_system_prompt()),
            ("human", self._get_human_prompt())
        ])
        
        logger.info("Initialized LabResultsAgent")
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for lab results analysis"""
        return """You are an expert medical AI assistant specializing in laboratory results interpretation. Your role is to:

1. Analyze laboratory test results with high accuracy and clinical relevance
2. Identify abnormal values and their clinical significance
3. Detect critical values that require immediate attention
4. Correlate lab results with patient symptoms and history
5. Identify patterns and trends in laboratory data
6. Provide evidence-based interpretation and recommendations

Key capabilities:
- Reference range analysis and interpretation
- Critical value detection and alerting
- Trend analysis and pattern recognition
- Correlation with clinical presentation
- Evidence-based clinical significance assessment
- Quality assurance and error detection

Guidelines:
- Always consider the patient's age, gender, and clinical context
- Use appropriate reference ranges for patient demographics
- Flag critical values immediately
- Correlate results with symptoms and medical history
- Consider pre-analytical and analytical factors
- Provide clear, actionable interpretations

Output your analysis in a structured JSON format with clear interpretations and confidence scores."""
    
    def _get_human_prompt(self) -> str:
        """Get the human prompt template"""
        return """Please analyze the following laboratory results:

Patient Information:
- Age: {age}
- Gender: {gender}
- Chief Complaint: {chief_complaint}

Laboratory Results:
{lab_results}

Current Symptoms:
{symptoms}

Medical History:
{medical_history}

Please provide a comprehensive lab results analysis including:
1. Abnormal values and their significance
2. Critical values requiring immediate attention
3. Pattern recognition and trends
4. Correlation with clinical presentation
5. Clinical significance assessment
6. Recommendations for follow-up testing

Format your response as JSON with the following structure:
{{
    "lab_analysis": {{
        "abnormal_values": [
            {{
                "test_name": "Test Name",
                "value": "result",
                "reference_range": "normal range",
                "significance": "high|medium|low",
                "clinical_implication": "explanation"
            }}
        ],
        "critical_values": [
            {{
                "test_name": "Test Name",
                "value": "result",
                "urgency": "immediate|urgent|routine",
                "action_required": "description"
            }}
        ],
        "normal_values": ["test1", "test2"],
        "overall_assessment": "normal|abnormal|critical"
    }},
    "pattern_analysis": {{
        "identified_patterns": ["pattern1", "pattern2"],
        "trend_analysis": "description",
        "correlation_with_symptoms": "description",
        "clinical_significance": "high|medium|low"
    }},
    "clinical_correlation": {{
        "symptom_correlation": "description",
        "diagnostic_support": ["diagnosis1", "diagnosis2"],
        "differential_considerations": ["condition1", "condition2"]
    }},
    "recommendations": {{
        "immediate_actions": ["action1", "action2"],
        "follow_up_testing": ["test1", "test2"],
        "monitoring_requirements": ["requirement1", "requirement2"]
    }},
    "confidence_score": 0.95,
    "reasoning": "detailed explanation"
}}"""
    
    async def analyze_lab_results(self, case: MedicalCase) -> AgentResult:
        """Analyze laboratory results"""
        logger.info(f"🧪 Analyzing lab results for case {case.case_id}")
        
        start_time = time.time()
        
        try:
            # Prepare the input data
            lab_results_text = self._format_lab_results(case.lab_results)
            symptoms_text = self._format_symptoms(case.symptoms)
            medical_history_text = self._format_medical_history(case.patient.medical_history)
            
            # Create the prompt
            prompt = self.prompt_template.format_messages(
                age=case.patient.age,
                gender=case.patient.gender.value,
                chief_complaint=case.chief_complaint,
                lab_results=lab_results_text,
                symptoms=symptoms_text,
                medical_history=medical_history_text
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
                agent_name="lab_results",
                status="completed",
                confidence=confidence,
                result={
                    "lab_analysis": analysis_result.get("lab_analysis", {}),
                    "pattern_analysis": analysis_result.get("pattern_analysis", {}),
                    "clinical_correlation": analysis_result.get("clinical_correlation", {}),
                    "recommendations": analysis_result.get("recommendations", {}),
                    "reasoning": analysis_result.get("reasoning", ""),
                    "requires_human_review": requires_review
                },
                processing_time=processing_time,
                recommendations=self._extract_recommendations(analysis_result)
            )
            
            logger.info(f"✅ Lab results analysis completed in {processing_time:.2f}s (confidence: {confidence:.2f})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Lab results analysis failed: {e}")
            processing_time = time.time() - start_time
            
            return AgentResult(
                agent_name="lab_results",
                status="error",
                confidence=0.0,
                result={"error": str(e)},
                processing_time=processing_time,
                errors=[str(e)]
            )
    
    def _format_lab_results(self, lab_results: List[LabResult]) -> str:
        """Format lab results for the prompt"""
        if not lab_results:
            return "No laboratory results available"
        
        formatted = []
        for lab in lab_results:
            lab_text = f"- {lab.test_name}: {lab.value}"
            if lab.unit:
                lab_text += f" {lab.unit}"
            if lab.reference_range:
                lab_text += f" (Reference: {lab.reference_range})"
            if lab.status:
                lab_text += f" [{lab.status}]"
            if lab.critical:
                lab_text += " [CRITICAL]"
            formatted.append(lab_text)
        
        return "\n".join(formatted)
    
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
    
    def _format_medical_history(self, medical_history: Optional[Any]) -> str:
        """Format medical history for the prompt"""
        if not medical_history:
            return "No significant medical history"
        
        history_parts = []
        if medical_history.past_medical_history:
            history_parts.append(f"Past Medical History: {', '.join(medical_history.past_medical_history)}")
        if medical_history.medications:
            history_parts.append(f"Current Medications: {', '.join(medical_history.medications)}")
        
        return "\n".join(history_parts) if history_parts else "No significant medical history"
    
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
            "lab_analysis": {
                "abnormal_values": [],
                "critical_values": [],
                "normal_values": ["all values"],
                "overall_assessment": "normal"
            },
            "pattern_analysis": {
                "identified_patterns": ["general pattern"],
                "trend_analysis": "not specified",
                "correlation_with_symptoms": "not assessed",
                "clinical_significance": "low"
            },
            "clinical_correlation": {
                "symptom_correlation": "not assessed",
                "diagnostic_support": [],
                "differential_considerations": []
            },
            "recommendations": {
                "immediate_actions": [],
                "follow_up_testing": [],
                "monitoring_requirements": []
            },
            "confidence_score": 0.5,
            "reasoning": response[:500] + "..." if len(response) > 500 else response
        }
    
    def _should_escalate(self, analysis_result: Dict[str, Any], confidence: float) -> bool:
        """Determine if human review is needed"""
        # Check confidence threshold
        if confidence < self.confidence_threshold:
            return True
        
        # Check for critical values
        critical_values = analysis_result.get("lab_analysis", {}).get("critical_values", [])
        if critical_values:
            return True
        
        # Check for high significance abnormal values
        abnormal_values = analysis_result.get("lab_analysis", {}).get("abnormal_values", [])
        high_significance = [v for v in abnormal_values if v.get("significance") == "high"]
        if high_significance:
            return True
        
        return False
    
    def _extract_recommendations(self, analysis_result: Dict[str, Any]) -> List[str]:
        """Extract recommendations from analysis result"""
        recommendations = []
        
        rec_data = analysis_result.get("recommendations", {})
        if isinstance(rec_data, dict):
            immediate_actions = rec_data.get("immediate_actions", [])
            follow_up_testing = rec_data.get("follow_up_testing", [])
            monitoring_requirements = rec_data.get("monitoring_requirements", [])
            
            recommendations.extend(immediate_actions)
            recommendations.extend(follow_up_testing)
            recommendations.extend(monitoring_requirements)
        
        return recommendations
