from fpdf import FPDF
import datetime
import os

class AuthenticaReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Authentica AI Analysis Report', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def generate_report(self, data: dict, output_path: str):
        self.add_page()
        self.set_font('Arial', '', 12)
        
        # Summary Section
        self.set_fill_color(240, 240, 240)
        self.cell(0, 10, 'General Information', 1, 1, 'L', fill=True)
        self.cell(40, 10, 'Video Name:', 0)
        self.cell(0, 10, str(data.get('video_name', 'Unknown')), 0, 1)
        self.cell(40, 10, 'Timestamp:', 0)
        self.cell(0, 10, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 0, 1)
        self.ln(5)

        # Metrics Section
        self.set_fill_color(230, 240, 255)
        self.cell(0, 10, 'Analysis Results', 1, 1, 'L', fill=True)
        
        metrics = [
            ('Deepfake Probability', f"{data.get('deepfake_score', 0):.1f}%"),
            ('Detected BPM', f"{data.get('bpm', 0)}"),
            ('rPPG Confidence', f"{data.get('rppg_confidence', 0):.1f}%"),
            ('Final Authenticity Score', f"{data.get('final_score', 0):.1f}%"),
            ('Risk Level', f"{data.get('risk_level', 'Unknown')}")
        ]

        for label, value in metrics:
            self.cell(60, 10, label, 0)
            self.cell(0, 10, value, 0, 1)
        
        self.ln(10)
        
        # Methodology Short Note
        self.set_font('Arial', 'B', 10)
        self.cell(0, 10, 'System Methodology:', 0, 1)
        self.set_font('Arial', '', 10)
        self.multi_cell(0, 8, "This analysis combines computer vision-based deepfake probability (weights from a pre-trained feature extractor) with biometric rPPG signal analysis. The rPPG module extracts subtle skin color variations from the forehead region to estimate human pulse frequency. A deviation from normal human physiology (50-120 BPM) or low confidence in the signal will lower the final authenticity score.")

        self.output(output_path)

report_generator = AuthenticaReport()
