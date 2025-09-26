"""
Streamlit UI for Human-in-the-Loop Medical Diagnosis System
Medical Professional Dashboard
"""

import streamlit as st
import asyncio
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
import time
from typing import Dict, Any, List

# Import the main system
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from main import MedicalDiagnosisSystem
from agents.medical_models import (
    MedicalCase, Patient, Symptom, LabResult, ImagingStudy, 
    MedicalHistory, VitalSigns, Gender, CaseStatus
)

# Page configuration
st.set_page_config(
    page_title="Medical Diagnosis AI System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-card {
        border-left-color: #28a745;
    }
    .warning-card {
        border-left-color: #ffc107;
    }
    .danger-card {
        border-left-color: #dc3545;
    }
    .agent-result {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


class MedicalDiagnosisUI:
    """Streamlit UI for the medical diagnosis system"""
    
    def __init__(self):
        """Initialize the UI"""
        if 'system' not in st.session_state:
            with st.spinner("Initializing Medical Diagnosis System..."):
                st.session_state.system = MedicalDiagnosisSystem()
        
        if 'cases' not in st.session_state:
            st.session_state.cases = []
        
        if 'results' not in st.session_state:
            st.session_state.results = []
    
    def run(self):
        """Run the main UI"""
        # Header
        st.markdown('<h1 class="main-header">🏥 Medical Diagnosis AI System</h1>', unsafe_allow_html=True)
        st.markdown("**Human-in-the-Loop Medical Diagnosis Automation**")
        
        # Sidebar
        self._render_sidebar()
        
        # Main content
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📋 Case Input", "🤖 AI Analysis", "👤 Human Review", "📊 Analytics", "⚙️ Settings"
        ])
        
        with tab1:
            self._render_case_input_tab()
        
        with tab2:
            self._render_ai_analysis_tab()
        
        with tab3:
            self._render_human_review_tab()
        
        with tab4:
            self._render_analytics_tab()
        
        with tab5:
            self._render_settings_tab()
    
    def _render_sidebar(self):
        """Render the sidebar"""
        st.sidebar.title("🏥 Medical AI System")
        
        # System status
        st.sidebar.markdown("### System Status")
        st.sidebar.success("🟢 System Online")
        st.sidebar.info(f"📊 Cases Processed: {len(st.session_state.cases)}")
        st.sidebar.info(f"🤖 AI Diagnoses: {sum(1 for r in st.session_state.results if not r.requires_human_review)}")
        st.sidebar.info(f"👤 Human Reviews: {sum(1 for r in st.session_state.results if r.requires_human_review)}")
        
        # Quick actions
        st.sidebar.markdown("### Quick Actions")
        if st.sidebar.button("🔄 Refresh System"):
            st.session_state.system = MedicalDiagnosisSystem()
            st.success("System refreshed!")
        
        if st.sidebar.button("📊 Generate Sample Cases"):
            self._generate_sample_cases()
        
        if st.sidebar.button("🧹 Clear All Data"):
            st.session_state.cases = []
            st.session_state.results = []
            st.success("Data cleared!")
    
    def _render_case_input_tab(self):
        """Render the case input tab"""
        st.header("📋 Medical Case Input")
        
        # Case input form
        with st.form("case_input_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Patient Information")
                age = st.number_input("Age", min_value=0, max_value=120, value=45)
                gender = st.selectbox("Gender", ["M", "F", "O", "U"])
                weight = st.number_input("Weight (kg)", min_value=10.0, max_value=300.0, value=70.0)
                
                st.subheader("Vital Signs")
                temperature = st.number_input("Temperature (°C)", min_value=30.0, max_value=45.0, value=37.0)
                heart_rate = st.number_input("Heart Rate (BPM)", min_value=30, max_value=300, value=80)
                bp_systolic = st.number_input("Systolic BP (mmHg)", min_value=60, max_value=300, value=120)
                bp_diastolic = st.number_input("Diastolic BP (mmHg)", min_value=30, max_value=200, value=80)
                respiratory_rate = st.number_input("Respiratory Rate (/min)", min_value=5, max_value=60, value=16)
                oxygen_saturation = st.number_input("Oxygen Saturation (%)", min_value=70.0, max_value=100.0, value=98.0)
            
            with col2:
                st.subheader("Clinical Presentation")
                chief_complaint = st.text_input("Chief Complaint", "Chest pain")
                
                st.subheader("Symptoms")
                symptoms_text = st.text_area(
                    "Symptoms (one per line)",
                    "Chest pain\nShortness of breath\nNausea",
                    height=100
                )
                
                st.subheader("Medical History")
                past_history = st.text_input("Past Medical History", "Hypertension, Diabetes")
                medications = st.text_input("Current Medications", "Lisinopril, Metformin")
                allergies = st.text_input("Allergies", "Penicillin")
                
                st.subheader("Lab Results")
                lab_results_text = st.text_area(
                    "Lab Results (format: Test Name: Value Unit [Status])",
                    "Troponin I: 0.15 ng/mL [elevated]\nCBC: Normal\nBMP: Normal",
                    height=100
                )
            
            # Submit button
            submitted = st.form_submit_button("🚀 Process Case", use_container_width=True)
            
            if submitted:
                self._process_case_input(
                    age, gender, weight, temperature, heart_rate, bp_systolic, bp_diastolic,
                    respiratory_rate, oxygen_saturation, chief_complaint, symptoms_text,
                    past_history, medications, allergies, lab_results_text
                )
    
    def _process_case_input(self, age, gender, weight, temperature, heart_rate, bp_systolic, 
                           bp_diastolic, respiratory_rate, oxygen_saturation, chief_complaint,
                           symptoms_text, past_history, medications, allergies, lab_results_text):
        """Process the case input"""
        try:
            # Create patient
            patient = Patient(
                age=age,
                gender=Gender(gender),
                vital_signs=VitalSigns(
                    temperature=temperature,
                    heart_rate=heart_rate,
                    blood_pressure_systolic=bp_systolic,
                    blood_pressure_diastolic=bp_diastolic,
                    respiratory_rate=respiratory_rate,
                    oxygen_saturation=oxygen_saturation,
                    weight=weight
                ),
                medical_history=MedicalHistory(
                    past_medical_history=[h.strip() for h in past_history.split(",") if h.strip()],
                    medications=[m.strip() for m in medications.split(",") if m.strip()],
                    allergies=[a.strip() for a in allergies.split(",") if a.strip()]
                )
            )
            
            # Create symptoms
            symptoms = []
            for symptom_line in symptoms_text.split("\n"):
                if symptom_line.strip():
                    symptom = Symptom(
                        name=symptom_line.strip(),
                        severity=5,  # Default severity
                        duration="Not specified"
                    )
                    symptoms.append(symptom)
            
            # Create lab results
            lab_results = []
            for lab_line in lab_results_text.split("\n"):
                if lab_line.strip():
                    parts = lab_line.split(":")
                    if len(parts) >= 2:
                        test_name = parts[0].strip()
                        value_part = parts[1].strip()
                        
                        # Parse value and status
                        value = value_part
                        unit = ""
                        status = "normal"
                        
                        if "[" in value_part and "]" in value_part:
                            value = value_part.split("[")[0].strip()
                            status = value_part.split("[")[1].split("]")[0].strip()
                        
                        if " " in value and any(u in value for u in ["mg/dL", "ng/mL", "mEq/L", "g/dL"]):
                            parts = value.split()
                            value = parts[0]
                            unit = " ".join(parts[1:])
                        
                        lab_result = LabResult(
                            test_name=test_name,
                            value=value,
                            unit=unit,
                            status=status
                        )
                        lab_results.append(lab_result)
            
            # Create case
            case = MedicalCase(
                patient=patient,
                chief_complaint=chief_complaint,
                symptoms=symptoms,
                lab_results=lab_results
            )
            
            # Add to session state
            st.session_state.cases.append(case)
            
            st.success(f"✅ Case {case.case_id} created successfully!")
            
        except Exception as e:
            st.error(f"❌ Error creating case: {e}")
    
    def _render_ai_analysis_tab(self):
        """Render the AI analysis tab"""
        st.header("🤖 AI Analysis")
        
        if not st.session_state.cases:
            st.info("No cases available. Please create a case in the Case Input tab.")
            return
        
        # Case selection
        case_options = [f"Case {case.case_id} - {case.chief_complaint}" for case in st.session_state.cases]
        selected_case_idx = st.selectbox("Select Case to Analyze", range(len(case_options)), format_func=lambda x: case_options[x])
        
        if selected_case_idx is not None:
            selected_case = st.session_state.cases[selected_case_idx]
            
            # Display case details
            with st.expander("📋 Case Details", expanded=True):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Patient:** {selected_case.patient.age}-year-old {selected_case.patient.gender.value}")
                    st.write(f"**Chief Complaint:** {selected_case.chief_complaint}")
                    st.write(f"**Symptoms:** {', '.join([s.name for s in selected_case.symptoms])}")
                
                with col2:
                    st.write(f"**Vital Signs:**")
                    vitals = selected_case.patient.vital_signs
                    if vitals:
                        st.write(f"- Temperature: {vitals.temperature}°C")
                        st.write(f"- Heart Rate: {vitals.heart_rate} BPM")
                        st.write(f"- BP: {vitals.blood_pressure_systolic}/{vitals.blood_pressure_diastolic} mmHg")
                        st.write(f"- RR: {vitals.respiratory_rate}/min")
                        st.write(f"- SpO2: {vitals.oxygen_saturation}%")
            
            # Process case button
            if st.button("🚀 Run AI Analysis", use_container_width=True):
                self._run_ai_analysis(selected_case)
    
    def _run_ai_analysis(self, case: MedicalCase):
        """Run AI analysis on a case"""
        with st.spinner("🤖 Running AI analysis..."):
            try:
                # Run the analysis
                result = asyncio.run(self.system.process_medical_case(case))
                
                # Add to results
                st.session_state.results.append(result)
                
                # Display results
                self._display_analysis_results(result)
                
            except Exception as e:
                st.error(f"❌ Analysis failed: {e}")
    
    def _display_analysis_results(self, result):
        """Display AI analysis results"""
        st.success("✅ AI Analysis Completed!")
        
        # Overall metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Confidence Score", f"{result.confidence_score:.2f}")
        
        with col2:
            st.metric("Processing Time", f"{result.processing_time:.2f}s")
        
        with col3:
            status = "Human Review" if result.requires_human_review else "AI Diagnosis"
            st.metric("Status", status)
        
        with col4:
            urgency = "High" if result.requires_human_review else "Low"
            st.metric("Urgency", urgency)
        
        # Primary diagnosis
        if result.primary_diagnosis:
            st.subheader("🏥 Primary Diagnosis")
            primary = result.primary_diagnosis
            if isinstance(primary, dict):
                st.write(f"**Diagnosis:** {primary.get('name', 'Unknown')}")
                st.write(f"**Confidence:** {primary.get('confidence', 0):.2f}")
                st.write(f"**Probability:** {primary.get('probability', 0):.2f}")
        
        # Differential diagnoses
        if result.differential_diagnoses:
            st.subheader("🔍 Differential Diagnoses")
            for i, diagnosis in enumerate(result.differential_diagnoses[:5], 1):
                with st.container():
                    st.write(f"**{i}. {diagnosis.name}**")
                    st.write(f"   Confidence: {diagnosis.confidence:.2f}")
                    if diagnosis.evidence:
                        st.write(f"   Evidence: {', '.join(diagnosis.evidence[:3])}")
        
        # Risk assessment
        if result.risk_assessment:
            st.subheader("⚠️ Risk Assessment")
            risk = result.risk_assessment
            if isinstance(risk, dict):
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Risk Level:** {risk.get('risk_level', 'Unknown')}")
                    st.write(f"**Urgency:** {risk.get('urgency_level', 'Unknown')}")
                with col2:
                    st.write(f"**Risk Score:** {risk.get('overall_risk_score', 0):.2f}")
                    if risk.get('complications'):
                        st.write(f"**Complications:** {', '.join(risk['complications'][:3])}")
        
        # Treatment recommendations
        if result.treatment_recommendations:
            st.subheader("💊 Treatment Recommendations")
            for i, treatment in enumerate(result.treatment_recommendations[:3], 1):
                with st.container():
                    st.write(f"**{i}. {treatment.name}**")
                    if treatment.description:
                        st.write(f"   Description: {treatment.description}")
                    if treatment.dosage:
                        st.write(f"   Dosage: {treatment.dosage}")
                    if treatment.frequency:
                        st.write(f"   Frequency: {treatment.frequency}")
        
        # Agent results
        if result.agent_results:
            st.subheader("🤖 Agent Analysis Results")
            for agent_name, agent_result in result.agent_results.items():
                with st.expander(f"{agent_name.replace('_', ' ').title()}", expanded=False):
                    if hasattr(agent_result, 'confidence'):
                        st.write(f"**Confidence:** {agent_result.confidence:.2f}")
                        st.write(f"**Status:** {agent_result.status}")
                        st.write(f"**Processing Time:** {agent_result.processing_time:.2f}s")
                        
                        if agent_result.recommendations:
                            st.write("**Recommendations:**")
                            for rec in agent_result.recommendations[:3]:
                                st.write(f"- {rec}")
    
    def _render_human_review_tab(self):
        """Render the human review tab"""
        st.header("👤 Human Review")
        
        # Filter cases that require human review
        human_review_cases = [r for r in st.session_state.results if r.requires_human_review]
        
        if not human_review_cases:
            st.info("No cases require human review at this time.")
            return
        
        st.write(f"**Cases requiring human review:** {len(human_review_cases)}")
        
        # Display cases requiring review
        for i, result in enumerate(human_review_cases):
            with st.expander(f"Case {result.case_id} - Review Required", expanded=True):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Confidence Score:** {result.confidence_score:.2f}")
                    st.write(f"**Escalation Reason:** {result.escalation_reason}")
                    st.write(f"**Processing Time:** {result.processing_time:.2f}s")
                
                with col2:
                    if result.primary_diagnosis:
                        primary = result.primary_diagnosis
                        if isinstance(primary, dict):
                            st.write(f"**AI Diagnosis:** {primary.get('name', 'Unknown')}")
                            st.write(f"**AI Confidence:** {primary.get('confidence', 0):.2f}")
                
                # Human review form
                with st.form(f"human_review_form_{i}"):
                    st.subheader("Human Review")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        reviewer_id = st.text_input("Reviewer ID", key=f"reviewer_{i}")
                        reviewer_specialty = st.selectbox(
                            "Specialty", 
                            ["Internal Medicine", "Cardiology", "Emergency Medicine", "Other"],
                            key=f"specialty_{i}"
                        )
                        diagnosis_agreement = st.radio(
                            "Agree with AI diagnosis?",
                            ["Yes", "No", "Partially"],
                            key=f"agreement_{i}"
                        )
                    
                    with col2:
                        diagnosis_accuracy = st.slider(
                            "Diagnosis Accuracy (1-10)",
                            min_value=1, max_value=10, value=7,
                            key=f"accuracy_{i}"
                        )
                        treatment_appropriateness = st.slider(
                            "Treatment Appropriateness (1-10)",
                            min_value=1, max_value=10, value=7,
                            key=f"treatment_{i}"
                        )
                        system_usefulness = st.slider(
                            "System Usefulness (1-10)",
                            min_value=1, max_value=10, value=7,
                            key=f"usefulness_{i}"
                        )
                    
                    feedback_comments = st.text_area(
                        "Additional Feedback",
                        key=f"comments_{i}"
                    )
                    
                    submitted = st.form_submit_button("Submit Review", key=f"submit_{i}")
                    
                    if submitted:
                        st.success("✅ Review submitted successfully!")
    
    def _render_analytics_tab(self):
        """Render the analytics tab"""
        st.header("📊 System Analytics")
        
        if not st.session_state.results:
            st.info("No analysis results available. Please run some analyses first.")
            return
        
        # Overall statistics
        total_cases = len(st.session_state.results)
        ai_diagnoses = sum(1 for r in st.session_state.results if not r.requires_human_review)
        human_reviews = sum(1 for r in st.session_state.results if r.requires_human_review)
        avg_confidence = sum(r.confidence_score for r in st.session_state.results) / total_cases
        avg_processing_time = sum(r.processing_time for r in st.session_state.results) / total_cases
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Cases", total_cases)
        
        with col2:
            st.metric("AI Diagnoses", ai_diagnoses, f"{ai_diagnoses/total_cases*100:.1f}%")
        
        with col3:
            st.metric("Human Reviews", human_reviews, f"{human_reviews/total_cases*100:.1f}%")
        
        with col4:
            st.metric("Avg Confidence", f"{avg_confidence:.2f}")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Confidence distribution
            confidence_data = [r.confidence_score for r in st.session_state.results]
            fig_confidence = px.histogram(
                x=confidence_data,
                nbins=20,
                title="Confidence Score Distribution",
                labels={"x": "Confidence Score", "y": "Count"}
            )
            st.plotly_chart(fig_confidence, use_container_width=True)
        
        with col2:
            # Processing time distribution
            time_data = [r.processing_time for r in st.session_state.results]
            fig_time = px.histogram(
                x=time_data,
                nbins=20,
                title="Processing Time Distribution",
                labels={"x": "Processing Time (s)", "y": "Count"}
            )
            st.plotly_chart(fig_time, use_container_width=True)
        
        # Agent performance
        st.subheader("🤖 Agent Performance")
        
        agent_performance = {}
        for result in st.session_state.results:
            for agent_name, agent_result in result.agent_results.items():
                if agent_name not in agent_performance:
                    agent_performance[agent_name] = []
                if hasattr(agent_result, 'confidence'):
                    agent_performance[agent_name].append(agent_result.confidence)
        
        if agent_performance:
            agent_df = pd.DataFrame([
                {
                    "Agent": agent_name.replace("_", " ").title(),
                    "Avg Confidence": sum(confidences) / len(confidences),
                    "Cases": len(confidences)
                }
                for agent_name, confidences in agent_performance.items()
            ])
            
            fig_agents = px.bar(
                agent_df,
                x="Agent",
                y="Avg Confidence",
                title="Average Agent Confidence Scores",
                color="Avg Confidence",
                color_continuous_scale="viridis"
            )
            st.plotly_chart(fig_agents, use_container_width=True)
    
    def _render_settings_tab(self):
        """Render the settings tab"""
        st.header("⚙️ System Settings")
        
        st.subheader("Configuration")
        
        # Display current configuration
        with st.expander("Current Configuration", expanded=True):
            config = st.session_state.system.config
            
            st.write("**Agent Settings:**")
            for agent_name, agent_config in config.get("agents", {}).items():
                st.write(f"- {agent_name}: {agent_config.get('model', 'Unknown')}")
            
            st.write("**Workflow Settings:**")
            workflow_config = config.get("workflow", {})
            st.write(f"- Max Processing Time: {workflow_config.get('max_processing_time', 'Unknown')}s")
            st.write(f"- Parallel Agents: {workflow_config.get('parallel_agents', 'Unknown')}")
            st.write(f"- Human Escalation Threshold: {workflow_config.get('human_escalation_threshold', 'Unknown')}")
        
        st.subheader("System Information")
        st.write(f"**System Version:** 1.0.0")
        st.write(f"**Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        st.write(f"**Total Cases Processed:** {len(st.session_state.cases)}")
        st.write(f"**Total Results:** {len(st.session_state.results)}")
    
    def _generate_sample_cases(self):
        """Generate sample cases"""
        with st.spinner("Generating sample cases..."):
            try:
                sample_cases = self.system.generate_sample_cases(3)
                st.session_state.cases.extend(sample_cases)
                st.success(f"✅ Generated {len(sample_cases)} sample cases!")
            except Exception as e:
                st.error(f"❌ Error generating sample cases: {e}")


def main():
    """Main function to run the Streamlit app"""
    ui = MedicalDiagnosisUI()
    ui.run()


if __name__ == "__main__":
    main()
