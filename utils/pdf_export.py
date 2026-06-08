from fpdf import FPDF
import pandas as pd
from datetime import datetime

class AeroMindPDF(FPDF):
    def header(self):
        self.set_font('helvetica', 'B', 15)
        self.cell(0, 10, 'AeroMind: Predictive Maintenance Report', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('helvetica', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def generate_fleet_report(fleet_summary: pd.DataFrame) -> bytes:
    pdf = AeroMindPDF()
    pdf.add_page()
    pdf.set_font('helvetica', size=12)
    
    pdf.cell(0, 10, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", 0, 1)
    pdf.cell(0, 10, f"Total Engines: {len(fleet_summary)}", 0, 1)
    
    critical_count = len(fleet_summary[fleet_summary['risk_level'] == 'Critical'])
    pdf.cell(0, 10, f"Critical Engines: {critical_count}", 0, 1)
    
    pdf.ln(10)
    pdf.set_font('helvetica', 'B', 12)
    pdf.cell(0, 10, 'At-Risk Engines Overview:', 0, 1)
    
    pdf.set_font('helvetica', size=10)
    for idx, row in fleet_summary[fleet_summary['risk_level'] != 'Healthy'].iterrows():
        pdf.cell(0, 8, f"Engine {row['engine_id']}: {row['risk_level']} - RUL: {row['predicted_rul']:.1f} cycles - Health: {row['health_score']}/100", 0, 1)
        
    return bytes(pdf.output())

def generate_engine_report(engine_id: int, summary_row: pd.Series, llm_report_text: str) -> bytes:
    pdf = AeroMindPDF()
    pdf.add_page()
    pdf.set_font('helvetica', size=12)
    
    pdf.cell(0, 10, f"Engine Diagnostic Report - ID {engine_id}", 0, 1)
    pdf.cell(0, 10, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", 0, 1)
    pdf.ln(5)
    
    pdf.set_font('helvetica', 'B', 12)
    pdf.cell(0, 10, 'Metrics:', 0, 1)
    pdf.set_font('helvetica', size=11)
    pdf.cell(0, 8, f"Health Score: {summary_row['health_score']}/100", 0, 1)
    pdf.cell(0, 8, f"Risk Level: {summary_row['risk_level']}", 0, 1)
    pdf.cell(0, 8, f"Predicted RUL: {summary_row['predicted_rul']:.1f} cycles", 0, 1)
    
    pdf.ln(10)
    pdf.set_font('helvetica', 'B', 12)
    pdf.cell(0, 10, 'AI Maintenance Advisor Analysis:', 0, 1)
    pdf.set_font('helvetica', size=10)
    
    # Split text to handle multi-line
    for line in llm_report_text.split('\n'):
        pdf.multi_cell(0, 6, line.encode('latin-1', 'replace').decode('latin-1'))
        
    return bytes(pdf.output())
