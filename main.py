"""
Human-in-the-Loop Medical Diagnosis Automation System
Main entry point for the medical diagnosis system
"""

import os
import sys
import logging
import asyncio
from pathlib import Path
from typing import Dict, Any, List, Optional
import yaml
import time
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Add project root to path
sys.path.append(str(Path(__file__).parent))

# Import our custom modules
from agents.symptom_analysis_agent import SymptomAnalysisAgent
from agents.medical_history_agent import MedicalHistoryAgent
from agents.lab_results_agent import LabResultsAgent
from agents.imaging_analysis_agent import ImagingAnalysisAgent
from agents.differential_diagnosis_agent import DifferentialDiagnosisAgent
from agents.risk_assessment_agent import RiskAssessmentAgent
from agents.treatment_recommendation_agent import TreatmentRecommendationAgent
from agents.human_loop_coordinator_agent import HumanLoopCoordinatorAgent
from agents.medical_models import (
    MedicalCase, Patient, Symptom, LabResult, ImagingStudy, 
    MedicalHistory, VitalSigns, DiagnosisResult, HumanReview,
    CaseStatus, Gender, UrgencyLevel, ConfidenceLevel
)

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MedicalDiagnosisSystem:
    """Main medical diagnosis system with human-in-the-loop capabilities"""
    
    def __init__(self, config_path: str = "config/medical_config.yaml"):
        """Initialize the medical diagnosis system"""
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
        # Initialize agents
        self.agents = self._initialize_agents()
        
        logger.info("Initialized MedicalDiagnosisSystem")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        if not self.config_path.exists():
            logger.warning(f"Config file not found at {self.config_path}, using defaults")
            return self._get_default_config()
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        logger.info(f"Loaded configuration from {self.config_path}")
        return config
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            "agents": {
                "symptom_analysis": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": 0.1,
                    "max_tokens": 1500,
                    "timeout": 30,
                    "confidence_threshold": 0.7
                },
                "medical_history": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": 0.1,
                    "max_tokens": 2000,
                    "timeout": 45,
                    "confidence_threshold": 0.8
                },
                "lab_results": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": 0.05,
                    "max_tokens": 1000,
                    "timeout": 20,
                    "confidence_threshold": 0.9
                },
                "imaging_analysis": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4-vision"),
                    "temperature": 0.1,
                    "max_tokens": 1500,
                    "timeout": 60,
                    "confidence_threshold": 0.8
                },
                "differential_diagnosis": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": 0.1,
                    "max_tokens": 2500,
                    "timeout": 45,
                    "confidence_threshold": 0.75
                },
                "risk_assessment": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": 0.05,
                    "max_tokens": 1200,
                    "timeout": 30,
                    "confidence_threshold": 0.85
                },
                "treatment_recommendation": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": 0.1,
                    "max_tokens": 2000,
                    "timeout": 40,
                    "confidence_threshold": 0.8
                },
                "human_loop_coordinator": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": 0.2,
                    "max_tokens": 1500,
                    "timeout": 25,
                    "confidence_threshold": 0.7
                }
            },
            "workflow": {
                "max_processing_time": int(os.getenv("CASE_PROCESSING_TIMEOUT", "300")),
                "parallel_agents": int(os.getenv("PARALLEL_AGENTS", "5")),
                "human_escalation_threshold": float(os.getenv("HUMAN_ESCALATION_THRESHOLD", "0.7")),
                "retry_attempts": int(os.getenv("MAX_RETRY_ATTEMPTS", "3")),
                "state_persistence": True
            },
            "human_loop": {
                "enabled": os.getenv("HUMAN_LOOP_ENABLED", "true").lower() == "true",
                "escalation_rules": [
                    {"condition": "confidence < 0.7", "action": "escalate_to_specialist"},
                    {"condition": "risk_score > 0.8", "action": "escalate_to_emergency"},
                    {"condition": "multiple_diagnoses", "action": "escalate_to_consultation"}
                ]
            }
        }
    
    def _initialize_agents(self) -> Dict[str, Any]:
        """Initialize all agents"""
        logger.info("🤖 Initializing medical diagnosis agents...")
        
        agents = {
            "symptom_analysis": SymptomAnalysisAgent(self.config["agents"]["symptom_analysis"]),
            "medical_history": MedicalHistoryAgent(self.config["agents"]["medical_history"]),
            "lab_results": LabResultsAgent(self.config["agents"]["lab_results"]),
            "imaging_analysis": ImagingAnalysisAgent(self.config["agents"]["imaging_analysis"]),
            "differential_diagnosis": DifferentialDiagnosisAgent(self.config["agents"]["differential_diagnosis"]),
            "risk_assessment": RiskAssessmentAgent(self.config["agents"]["risk_assessment"]),
            "treatment_recommendation": TreatmentRecommendationAgent(self.config["agents"]["treatment_recommendation"]),
            "human_loop_coordinator": HumanLoopCoordinatorAgent(self.config["agents"]["human_loop_coordinator"])
        }
        
        logger.info(f"✅ Initialized {len(agents)} agents")
        return agents
    
    async def process_medical_case(self, case: MedicalCase) -> DiagnosisResult:
        """Process a medical case through the AI diagnosis system"""
        logger.info(f"🏥 Processing medical case: {case.case_id}")
        
        start_time = time.time()
        
        try:
            # Update case status
            case.status = CaseStatus.PROCESSING
            case.updated_at = datetime.now()
            
            # Step 1: Symptom Analysis
            logger.info("🔍 Step 1: Analyzing symptoms...")
            symptom_result = await self.agents["symptom_analysis"].analyze_symptoms(case)
            
            # Step 2: Medical History Analysis
            logger.info("📋 Step 2: Analyzing medical history...")
            history_result = await self.agents["medical_history"].analyze_medical_history(case)
            
            # Step 3: Lab Results Analysis
            logger.info("🧪 Step 3: Analyzing lab results...")
            lab_result = await self.agents["lab_results"].analyze_lab_results(case)
            
            # Step 4: Imaging Analysis
            logger.info("📸 Step 4: Analyzing imaging studies...")
            imaging_result = await self.agents["imaging_analysis"].analyze_imaging_studies(case)
            
            # Step 5: Differential Diagnosis
            logger.info("🧠 Step 5: Generating differential diagnosis...")
            diagnosis_result = await self.agents["differential_diagnosis"].generate_differential_diagnosis(
                case, symptom_result.result
            )
            
            # Step 6: Risk Assessment
            logger.info("⚠️ Step 6: Assessing risk and urgency...")
            risk_result = await self.agents["risk_assessment"].assess_risk(
                case, {
                    "symptom_analysis": symptom_result,
                    "differential_diagnosis": diagnosis_result
                }
            )
            
            # Step 7: Treatment Recommendations
            logger.info("💊 Step 7: Recommending treatments...")
            treatment_result = await self.agents["treatment_recommendation"].recommend_treatments(
                case, {
                    "differential_diagnosis": diagnosis_result,
                    "risk_assessment": risk_result
                }
            )
            
            # Step 8: Human Loop Coordination
            logger.info("👤 Step 8: Coordinating human review...")
            human_loop_result = await self.agents["human_loop_coordinator"].coordinate_human_review(
                case, {
                    "symptom_analysis": symptom_result,
                    "medical_history": history_result,
                    "lab_results": lab_result,
                    "imaging_analysis": imaging_result,
                    "differential_diagnosis": diagnosis_result,
                    "risk_assessment": risk_result,
                    "treatment_recommendation": treatment_result
                }
            )
            
            processing_time = time.time() - start_time
            
            # Determine if human review is needed
            requires_human_review = human_loop_result.result.get("requires_human_review", False)
            
            # Calculate overall confidence
            agent_results = {
                "symptom_analysis": symptom_result,
                "medical_history": history_result,
                "lab_results": lab_result,
                "imaging_analysis": imaging_result,
                "differential_diagnosis": diagnosis_result,
                "risk_assessment": risk_result,
                "treatment_recommendation": treatment_result,
                "human_loop_coordinator": human_loop_result
            }
            
            overall_confidence = self._calculate_overall_confidence(agent_results)
            
            # Create diagnosis result
            diagnosis_result_obj = DiagnosisResult(
                case_id=case.case_id,
                primary_diagnosis=diagnosis_result.result.get("primary_diagnosis"),
                differential_diagnoses=diagnosis_result.result.get("differential_diagnoses", []),
                risk_assessment=risk_result.result.get("risk_assessment"),
                treatment_recommendations=treatment_result.result.get("treatment_recommendations", []),
                confidence_score=overall_confidence,
                requires_human_review=requires_human_review,
                escalation_reason=human_loop_result.result.get("escalation_decision", {}).get("escalation_reason"),
                processing_time=processing_time,
                agent_results=agent_results,
                created_at=datetime.now()
            )
            
            # Update case status
            if requires_human_review:
                case.status = CaseStatus.HUMAN_REVIEW
            else:
                case.status = CaseStatus.AI_DIAGNOSIS
            
            case.updated_at = datetime.now()
            
            logger.info(f"✅ Case processing completed in {processing_time:.2f}s")
            logger.info(f"📊 Overall confidence: {overall_confidence:.2f}")
            logger.info(f"👤 Human review required: {requires_human_review}")
            
            return diagnosis_result_obj
            
        except Exception as e:
            logger.error(f"❌ Case processing failed: {e}")
            case.status = CaseStatus.ERROR
            case.updated_at = datetime.now()
            
            processing_time = time.time() - start_time
            
            return DiagnosisResult(
                case_id=case.case_id,
                confidence_score=0.0,
                requires_human_review=True,
                escalation_reason=f"System error: {str(e)}",
                processing_time=processing_time,
                agent_results={},
                created_at=datetime.now()
            )
    
    def _calculate_overall_confidence(self, agent_results: Dict[str, Any]) -> float:
        """Calculate overall confidence score from agent results"""
        confidences = []
        weights = {
            "symptom_analysis": 0.15,
            "medical_history": 0.10,
            "lab_results": 0.20,
            "imaging_analysis": 0.15,
            "differential_diagnosis": 0.25,
            "risk_assessment": 0.10,
            "treatment_recommendation": 0.05
        }
        
        for agent_name, result in agent_results.items():
            if agent_name in weights and hasattr(result, 'confidence'):
                confidences.append((result.confidence, weights[agent_name]))
        
        if not confidences:
            return 0.5
        
        weighted_confidence = sum(conf * weight for conf, weight in confidences)
        total_weight = sum(weight for _, weight in confidences)
        
        return weighted_confidence / total_weight if total_weight > 0 else 0.5
    
    async def process_batch_cases(self, cases: List[MedicalCase]) -> List[DiagnosisResult]:
        """Process multiple cases in parallel"""
        logger.info(f"📦 Processing batch of {len(cases)} cases...")
        
        start_time = time.time()
        
        # Process cases in parallel
        tasks = [self.process_medical_case(case) for case in cases]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append(DiagnosisResult(
                    case_id=cases[i].case_id,
                    confidence_score=0.0,
                    requires_human_review=True,
                    escalation_reason=f"Processing error: {str(result)}",
                    processing_time=0,
                    agent_results={},
                    created_at=datetime.now()
                ))
            else:
                processed_results.append(result)
        
        batch_time = time.time() - start_time
        
        # Calculate batch statistics
        ai_diagnoses = sum(1 for r in processed_results if not r.requires_human_review)
        human_reviews = sum(1 for r in processed_results if r.requires_human_review)
        avg_confidence = sum(r.confidence_score for r in processed_results) / len(processed_results)
        
        logger.info(f"✅ Batch processing completed in {batch_time:.2f}s")
        logger.info(f"📊 Results: {ai_diagnoses} AI diagnoses, {human_reviews} human reviews")
        logger.info(f"📈 Average confidence: {avg_confidence:.2f}")
        
        return processed_results
    
    def generate_sample_cases(self, num_cases: int = 10) -> List[MedicalCase]:
        """Generate sample medical cases for testing"""
        logger.info(f"🏥 Generating {num_cases} sample medical cases...")
        
        import random
        
        # Sample data
        chief_complaints = [
            "Chest pain", "Shortness of breath", "Headache", "Abdominal pain",
            "Fever", "Fatigue", "Dizziness", "Nausea", "Back pain", "Joint pain"
        ]
        
        symptoms_data = [
            {"name": "Chest pain", "severity": 8, "duration": "2 hours"},
            {"name": "Shortness of breath", "severity": 7, "duration": "1 day"},
            {"name": "Headache", "severity": 6, "duration": "3 days"},
            {"name": "Abdominal pain", "severity": 7, "duration": "1 day"},
            {"name": "Fever", "severity": 5, "duration": "2 days"},
            {"name": "Fatigue", "severity": 4, "duration": "1 week"},
            {"name": "Dizziness", "severity": 6, "duration": "1 day"},
            {"name": "Nausea", "severity": 5, "duration": "1 day"},
            {"name": "Back pain", "severity": 6, "duration": "3 days"},
            {"name": "Joint pain", "severity": 5, "duration": "1 week"}
        ]
        
        lab_tests = [
            {"name": "Complete Blood Count", "value": "Normal", "unit": "", "status": "normal"},
            {"name": "Basic Metabolic Panel", "value": "Normal", "unit": "", "status": "normal"},
            {"name": "Troponin", "value": "0.02", "unit": "ng/mL", "status": "normal"},
            {"name": "D-dimer", "value": "0.5", "unit": "mg/L", "status": "normal"},
            {"name": "C-reactive protein", "value": "2.1", "unit": "mg/L", "status": "elevated"}
        ]
        
        cases = []
        for i in range(num_cases):
            # Create patient
            patient = Patient(
                age=random.randint(25, 75),
                gender=random.choice([Gender.MALE, Gender.FEMALE]),
                vital_signs=VitalSigns(
                    temperature=round(random.uniform(36.5, 38.5), 1),
                    heart_rate=random.randint(60, 100),
                    blood_pressure_systolic=random.randint(110, 140),
                    blood_pressure_diastolic=random.randint(70, 90),
                    respiratory_rate=random.randint(12, 20),
                    oxygen_saturation=random.randint(95, 100)
                ),
                medical_history=MedicalHistory(
                    past_medical_history=["Hypertension", "Diabetes"] if random.random() > 0.5 else [],
                    medications=["Lisinopril", "Metformin"] if random.random() > 0.5 else [],
                    allergies=["Penicillin"] if random.random() > 0.7 else []
                )
            )
            
            # Create symptoms
            chief_complaint = random.choice(chief_complaints)
            symptoms = []
            for symptom_data in random.sample(symptoms_data, random.randint(1, 3)):
                if symptom_data["name"] == chief_complaint or random.random() > 0.3:
                    symptom = Symptom(
                        name=symptom_data["name"],
                        severity=symptom_data["severity"],
                        duration=symptom_data["duration"]
                    )
                    symptoms.append(symptom)
            
            # Create lab results
            lab_results = []
            for lab_test in random.sample(lab_tests, random.randint(2, 4)):
                lab_result = LabResult(
                    test_name=lab_test["name"],
                    value=lab_test["value"],
                    unit=lab_test["unit"],
                    status=lab_test["status"]
                )
                lab_results.append(lab_result)
            
            # Create imaging studies
            imaging_studies = []
            if random.random() > 0.5:
                imaging_study = ImagingStudy(
                    study_type="Chest X-ray",
                    body_part="chest",
                    findings="No acute findings" if random.random() > 0.3 else "Mild cardiomegaly"
                )
                imaging_studies.append(imaging_study)
            
            # Create case
            case = MedicalCase(
                patient=patient,
                chief_complaint=chief_complaint,
                symptoms=symptoms,
                lab_results=lab_results,
                imaging_studies=imaging_studies
            )
            
            cases.append(case)
        
        logger.info(f"✅ Generated {len(cases)} sample cases")
        return cases
    
    async def run_demo(self):
        """Run a demonstration of the medical diagnosis system"""
        print("🏥 HUMAN-IN-THE-LOOP MEDICAL DIAGNOSIS SYSTEM DEMO")
        print("="*80)
        print("This demo showcases:")
        print("• AI-powered medical diagnosis assistance")
        print("• Multi-agent collaboration for comprehensive analysis")
        print("• Human-in-the-loop decision making")
        print("• Risk assessment and urgency classification")
        print("• Evidence-based treatment recommendations")
        print("• Intelligent escalation to medical experts")
        print("="*80)
        
        # Generate sample cases
        sample_cases = self.generate_sample_cases(5)
        
        # Process cases
        results = await self.process_batch_cases(sample_cases)
        
        # Display results
        self._display_results(results)
        
        return results
    
    def _display_results(self, results: List[DiagnosisResult]):
        """Display processing results"""
        print("\n" + "="*80)
        print("🎉 MEDICAL DIAGNOSIS SYSTEM RESULTS")
        print("="*80)
        
        # Calculate statistics
        total_cases = len(results)
        ai_diagnoses = sum(1 for r in results if not r.requires_human_review)
        human_reviews = sum(1 for r in results if r.requires_human_review)
        avg_confidence = sum(r.confidence_score for r in results) / len(results)
        avg_processing_time = sum(r.processing_time for r in results) / len(results)
        
        print(f"📊 Case Statistics:")
        print(f"   • Total Cases: {total_cases}")
        print(f"   • AI Diagnoses: {ai_diagnoses}")
        print(f"   • Human Reviews: {human_reviews}")
        print(f"   • Average Confidence: {avg_confidence:.2f}")
        print(f"   • Average Processing Time: {avg_processing_time:.2f}s")
        
        print(f"\n📋 Individual Case Results:")
        for i, result in enumerate(results):
            status_emoji = "🤖" if not result.requires_human_review else "👤"
            print(f"   {status_emoji} Case {result.case_id}: {'AI DIAGNOSIS' if not result.requires_human_review else 'HUMAN REVIEW'}")
            
            if result.primary_diagnosis:
                primary = result.primary_diagnosis
                if isinstance(primary, dict):
                    print(f"      Primary: {primary.get('name', 'Unknown')}")
            
            print(f"      Confidence: {result.confidence_score:.2f}")
            print(f"      Processing Time: {result.processing_time:.2f}s")
            
            if result.requires_human_review and result.escalation_reason:
                print(f"      Escalation Reason: {result.escalation_reason}")
        
        print("\n📁 Output Directories:")
        print("   • Data: data/")
        print("   • Logs: logs/")
        print("   • Audit Trails: audit/")
        print("="*80)


async def main():
    """Main entry point"""
    # Initialize the medical diagnosis system
    system = MedicalDiagnosisSystem()
    
    # Run the demo
    results = await system.run_demo()
    
    return results


if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main())
