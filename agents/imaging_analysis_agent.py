"""
Imaging Analysis Agent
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

from .medical_models import ImagingStudy, MedicalCase, AgentResult

logger = logging.getLogger(__name__)


class ImagingAnalysisAgent:
    """AI agent for analyzing medical imaging studies"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the imaging analysis agent"""
        self.config = config
        self.model = ChatOpenAI(
            model=config.get("model", "gpt-4-vision"),
            temperature=config.get("temperature", 0.1),
            max_tokens=config.get("max_tokens", 1500),
            timeout=config.get("timeout", 60)
        )
        self.confidence_threshold = config.get("confidence_threshold", 0.8)
        
        # Initialize the prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", self._get_system_prompt()),
            ("human", self._get_human_prompt())
        ])
        
        logger.info("Initialized ImagingAnalysisAgent")
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for imaging analysis"""
        return """You are an expert medical AI assistant specializing in medical imaging analysis. Your role is to:

1. Analyze medical imaging studies with high accuracy and clinical relevance
2. Identify abnormalities and normal anatomical structures
3. Correlate imaging findings with clinical presentation
4. Provide evidence-based interpretations and recommendations
5. Identify urgent findings requiring immediate attention
6. Suggest appropriate follow-up imaging when needed

Key capabilities:
- Computer vision and pattern recognition
- Anatomical structure identification
- Abnormality detection and characterization
- Clinical correlation and significance assessment
- Urgent finding identification
- Evidence-based interpretation

Guidelines:
- Always consider the clinical context and patient presentation
- Use appropriate imaging terminology and descriptions
- Correlate findings with symptoms and medical history
- Identify urgent findings that require immediate attention
- Provide clear, actionable interpretations
- Consider limitations and artifacts

Output your analysis in a structured JSON format with clear interpretations and confidence scores."""
    
    def _get_human_prompt(self) -> str:
        """Get the human prompt template"""
        return """Please analyze the following medical imaging studies:

Patient Information:
- Age: {age}
- Gender: {gender}
- Chief Complaint: {chief_complaint}

Imaging Studies:
{imaging_studies}

Current Symptoms:
{symptoms}

Medical History:
{medical_history}

Please provide a comprehensive imaging analysis including:
1. Normal anatomical structures identified
2. Abnormalities and their characteristics
3. Clinical significance of findings
4. Correlation with symptoms and history
5. Urgent findings requiring attention
6. Recommendations for follow-up

Format your response as JSON with the following structure:
{{
    "imaging_analysis": {{
        "normal_findings": ["finding1", "finding2"],
        "abnormal_findings": [
            {{
                "finding": "description",
                "location": "anatomical location",
                "characteristics": "description",
                "significance": "high|medium|low",
                "clinical_implication": "explanation"
            }}
        ],
        "urgent_findings": ["finding1", "finding2"],
        "overall_assessment": "normal|abnormal|critical"
    }},
    "clinical_correlation": {{
        "symptom_correlation": "description",
        "diagnostic_support": ["diagnosis1", "diagnosis2"],
        "differential_considerations": ["condition1", "condition2"]
    }},
    "recommendations": {{
        "immediate_actions": ["action1", "action2"],
        "follow_up_imaging": ["study1", "study2"],
        "clinical_follow_up": ["follow_up1", "follow_up2"]
    }},
    "confidence_score": 0.85,
    "reasoning": "detailed explanation"
}}"""
    
    async def analyze_imaging_studies(self, case: MedicalCase) -> AgentResult:
        """Analyze medical imaging studies"""
        logger.info(f"📸 Analyzing imaging studies for case {case.case_id}")
        
        start_time = time.time()
        
        try:
            # Prepare the input data
            imaging_text = self._format_imaging_studies(case.imaging_studies)
            symptoms_text = self._format_symptoms(case.symptoms)
            medical_history_text = self._format_medical_history(case.patient.medical_history)
            
            # Create the prompt
            prompt = self.prompt_template.format_messages(
                age=case.patient.age,
                gender=case.patient.gender.value,
                chief_complaint=case.chief_complaint,
                imaging_studies=imaging_text,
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
                agent_name="imaging_analysis",
                status="completed",
                confidence=confidence,
                result={
                    "imaging_analysis": analysis_result.get("imaging_analysis", {}),
                    "clinical_correlation": analysis_result.get("clinical_correlation", {}),
                    "recommendations": analysis_result.get("recommendations", {}),
                    "reasoning": analysis_result.get("reasoning", ""),
                    "requires_human_review": requires_review
                },
                processing_time=processing_time,
                recommendations=self._extract_recommendations(analysis_result)
            )
            
            logger.info(f"✅ Imaging analysis completed in {processing_time:.2f}s (confidence: {confidence:.2f})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Imaging analysis failed: {e}")
            processing_time = time.time() - start_time
            
            return AgentResult(
                agent_name="imaging_analysis",
                status="error",
                confidence=0.0,
                result={"error": str(e)},
                processing_time=processing_time,
                errors=[str(e)]
            )
    
    def _format_imaging_studies(self, imaging_studies: List[ImagingStudy]) -> str:
        """Format imaging studies for the prompt"""
        if not imaging_studies:
            return "No imaging studies available"
        
        formatted = []
        for study in imaging_studies:
            study_text = f"- {study.study_type} of {study.body_part}"
            if study.findings:
                study_text += f"\n  Findings: {study.findings}"
            if study.impression:
                study_text += f"\n  Impression: {study.impression}"
            if study.recommendations:
                study_text += f"\n  Recommendations: {study.recommendations}"
            formatted.append(study_text)
        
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
            "imaging_analysis": {
                "normal_findings": ["normal anatomy"],
                "abnormal_findings": [],
                "urgent_findings": [],
                "overall_assessment": "normal"
            },
            "clinical_correlation": {
                "symptom_correlation": "not assessed",
                "diagnostic_support": [],
                "differential_considerations": []
            },
            "recommendations": {
                "immediate_actions": [],
                "follow_up_imaging": [],
                "clinical_follow_up": []
            },
            "confidence_score": 0.5,
            "reasoning": response[:500] + "..." if len(response) > 500 else response
        }
    
    def _should_escalate(self, analysis_result: Dict[str, Any], confidence: float) -> bool:
        """Determine if human review is needed"""
        # Check confidence threshold
        if confidence < self.confidence_threshold:
            return True
        
        # Check for urgent findings
        urgent_findings = analysis_result.get("imaging_analysis", {}).get("urgent_findings", [])
        if urgent_findings:
            return True
        
        # Check for high significance abnormal findings
        abnormal_findings = analysis_result.get("imaging_analysis", {}).get("abnormal_findings", [])
        high_significance = [f for f in abnormal_findings if f.get("significance") == "high"]
        if high_significance:
            return True
        
        return False
    
    def _extract_recommendations(self, analysis_result: Dict[str, Any]) -> List[str]:
        """Extract recommendations from analysis result"""
        recommendations = []
        
        rec_data = analysis_result.get("recommendations", {})
        if isinstance(rec_data, dict):
            immediate_actions = rec_data.get("immediate_actions", [])
            follow_up_imaging = rec_data.get("follow_up_imaging", [])
            clinical_follow_up = rec_data.get("clinical_follow_up", [])
            
            recommendations.extend(immediate_actions)
            recommendations.extend(follow_up_imaging)
            recommendations.extend(clinical_follow_up)
        
        return recommendations
