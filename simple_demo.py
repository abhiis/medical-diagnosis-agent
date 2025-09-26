"""
Simple Demo for Human-in-the-Loop Medical Diagnosis System
Demonstrates the core functionality without full complexity
"""

import asyncio
import logging
import time
from datetime import datetime
from typing import Dict, Any, List

# Import the main system
from main import MedicalDiagnosisSystem
from agents.medical_models import (
    MedicalCase, Patient, Symptom, LabResult, ImagingStudy, 
    MedicalHistory, VitalSigns, Gender
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SimpleMedicalDemo:
    """Simple demonstration of the medical diagnosis system"""
    
    def __init__(self):
        """Initialize the demo"""
        self.system = MedicalDiagnosisSystem()
        logger.info("Initialized SimpleMedicalDemo")
    
    def create_sample_case(self) -> MedicalCase:
        """Create a sample medical case for demonstration"""
        # Create patient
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
                past_medical_history=["Hypertension", "Type 2 Diabetes"],
                medications=["Lisinopril", "Metformin"],
                allergies=["Penicillin"],
                family_history=["Heart disease in father"]
            )
        )
        
        # Create symptoms
        symptoms = [
            Symptom(
                name="Chest pain",
                description="Sharp, stabbing pain in center of chest",
                severity=8,
                duration="2 hours",
                onset="sudden"
            ),
            Symptom(
                name="Shortness of breath",
                description="Difficulty breathing, worse with exertion",
                severity=6,
                duration="1 hour"
            ),
            Symptom(
                name="Nausea",
                description="Feeling of nausea without vomiting",
                severity=4,
                duration="30 minutes"
            )
        ]
        
        # Create lab results
        lab_results = [
            LabResult(
                test_name="Troponin I",
                value="0.15",
                unit="ng/mL",
                reference_range="<0.04",
                status="elevated",
                critical=True
            ),
            LabResult(
                test_name="Complete Blood Count",
                value="Normal",
                unit="",
                status="normal"
            ),
            LabResult(
                test_name="Basic Metabolic Panel",
                value="Normal",
                unit="",
                status="normal"
            )
        ]
        
        # Create imaging study
        imaging_studies = [
            ImagingStudy(
                study_type="Chest X-ray",
                body_part="chest",
                findings="Mild cardiomegaly, clear lung fields",
                impression="Possible cardiac enlargement"
            )
        ]
        
        # Create case
        case = MedicalCase(
            patient=patient,
            chief_complaint="Chest pain and shortness of breath",
            symptoms=symptoms,
            lab_results=lab_results,
            imaging_studies=imaging_studies
        )
        
        return case
    
    async def run_simple_demo(self):
        """Run a simple demonstration"""
        print("🏥 SIMPLE MEDICAL DIAGNOSIS DEMO")
        print("="*60)
        print("This demo shows:")
        print("• AI-powered symptom analysis")
        print("• Medical history evaluation")
        print("• Lab results interpretation")
        print("• Differential diagnosis generation")
        print("• Risk assessment and urgency classification")
        print("• Treatment recommendations")
        print("• Human-in-the-loop coordination")
        print("="*60)
        
        # Create sample case
        print("\n📋 Creating sample medical case...")
        case = self.create_sample_case()
        
        print(f"Patient: {case.patient.age}-year-old {case.patient.gender.value}")
        print(f"Chief Complaint: {case.chief_complaint}")
        print(f"Symptoms: {', '.join([s.name for s in case.symptoms])}")
        print(f"Lab Results: {len(case.lab_results)} tests")
        print(f"Imaging: {len(case.imaging_studies)} studies")
        
        # Process the case
        print(f"\n🤖 Processing case through AI diagnosis system...")
        start_time = time.time()
        
        try:
            result = await self.system.process_medical_case(case)
            processing_time = time.time() - start_time
            
            # Display results
            self._display_demo_results(result, processing_time)
            
        except Exception as e:
            print(f"❌ Demo failed: {e}")
            logger.error(f"Demo error: {e}")
    
    def _display_demo_results(self, result, processing_time: float):
        """Display demo results"""
        print(f"\n🎉 DIAGNOSIS RESULTS")
        print("="*60)
        
        print(f"⏱️ Processing Time: {processing_time:.2f} seconds")
        print(f"🎯 Overall Confidence: {result.confidence_score:.2f}")
        print(f"👤 Human Review Required: {'Yes' if result.requires_human_review else 'No'}")
        
        if result.escalation_reason:
            print(f"📢 Escalation Reason: {result.escalation_reason}")
        
        # Display primary diagnosis
        if result.primary_diagnosis:
            primary = result.primary_diagnosis
            if isinstance(primary, dict):
                print(f"\n🏥 PRIMARY DIAGNOSIS:")
                print(f"   • Diagnosis: {primary.get('name', 'Unknown')}")
                print(f"   • Confidence: {primary.get('confidence', 0):.2f}")
                print(f"   • Probability: {primary.get('probability', 0):.2f}")
        
        # Display differential diagnoses
        if result.differential_diagnoses:
            print(f"\n🔍 DIFFERENTIAL DIAGNOSES:")
            for i, diagnosis in enumerate(result.differential_diagnoses[:3], 1):
                print(f"   {i}. {diagnosis.name} (Confidence: {diagnosis.confidence:.2f})")
        
        # Display risk assessment
        if result.risk_assessment:
            risk = result.risk_assessment
            if isinstance(risk, dict):
                print(f"\n⚠️ RISK ASSESSMENT:")
                print(f"   • Risk Level: {risk.get('risk_level', 'Unknown')}")
                print(f"   • Urgency: {risk.get('urgency_level', 'Unknown')}")
                print(f"   • Risk Score: {risk.get('overall_risk_score', 0):.2f}")
        
        # Display treatment recommendations
        if result.treatment_recommendations:
            print(f"\n💊 TREATMENT RECOMMENDATIONS:")
            for i, treatment in enumerate(result.treatment_recommendations[:3], 1):
                print(f"   {i}. {treatment.name}")
                if treatment.description:
                    print(f"      Description: {treatment.description}")
                if treatment.dosage:
                    print(f"      Dosage: {treatment.dosage}")
        
        # Display agent results summary
        if result.agent_results:
            print(f"\n🤖 AGENT ANALYSIS SUMMARY:")
            for agent_name, agent_result in result.agent_results.items():
                if hasattr(agent_result, 'confidence'):
                    status = "✅" if agent_result.status == "completed" else "❌"
                    print(f"   {status} {agent_name.replace('_', ' ').title()}: {agent_result.confidence:.2f}")
        
        print(f"\n📊 SYSTEM PERFORMANCE:")
        print(f"   • Total Processing Time: {result.processing_time:.2f}s")
        print(f"   • Agents Used: {len(result.agent_results)}")
        print(f"   • Human Escalation: {'Required' if result.requires_human_review else 'Not Required'}")
        
        print("\n" + "="*60)
        print("✅ Demo completed successfully!")
        print("This demonstrates the AI system's ability to:")
        print("• Analyze complex medical cases")
        print("• Provide evidence-based diagnoses")
        print("• Assess risk and urgency appropriately")
        print("• Recommend appropriate treatments")
        print("• Escalate to human experts when needed")
        print("="*60)


async def main():
    """Main entry point for simple demo"""
    demo = SimpleMedicalDemo()
    await demo.run_simple_demo()


if __name__ == "__main__":
    asyncio.run(main())
