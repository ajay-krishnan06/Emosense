import cv2
from deepface import DeepFace
import pandas as pd
from datetime import datetime
from fpdf import FPDF
import matplotlib.pyplot as plt

# Initialize webcam
cap = cv2.VideoCapture(0)
log_data = []

print("🎥 Continuous emotion monitoring started... (Press 'q' or 'Esc' to stop)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        dominant_emotion = result[0]['dominant_emotion']
        timestamp = datetime.now()
        log_data.append({
            'Timestamp': timestamp,
            'Dominant Emotion': dominant_emotion
        })

        # Show live frame with dominant emotion
        cv2.putText(frame, f"{dominant_emotion}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Continuous Emotion Monitoring", frame)

    except Exception as e:
        print("Error:", e)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()

# Save CSV
csv_file = 'continuous_emotion_log.csv'
df = pd.DataFrame(log_data)
df.to_csv(csv_file, index=False)
print(f"✅ CSV report saved as '{csv_file}'")

# Generate Pie Chart
emotion_counts = df['Dominant Emotion'].value_counts()
plt.figure(figsize=(6,6))
plt.pie(emotion_counts, labels=emotion_counts.index, autopct='%1.1f%%', startangle=140)
plt.title('Dominant Emotions Distribution')
plt.tight_layout()
plt.savefig('emotion_pie_chart.png')
plt.close()

# Generate PDF report with summary + pie chart
pdf = FPDF()
pdf.add_page()
pdf.set_font("Arial", 'B', 16)
pdf.cell(0, 10, "Employee Continuous Emotion Report", ln=True, align='C')
pdf.ln(10)

pdf.set_font("Arial", '', 12)
# Generate summary paragraph (adjustable)
total_frames = len(df)
most_common = emotion_counts.idxmax()
percent_common = round(emotion_counts.max()/total_frames*100, 2)
summary_text = f"""During the monitoring session, a total of {total_frames} frames were recorded from the employee. 
The analysis indicates that the predominant emotion observed was '{most_common}', accounting for approximately {percent_common}% of the session. 
Other emotions were detected less frequently, suggesting that the employee was generally maintaining a steady emotional state during work hours. 
This data can be used by HR to understand stress levels and emotional well-being, helping to identify if interventions or support may be required. 
The accompanying pie chart illustrates the distribution of all dominant emotions captured during the session."""
pdf.multi_cell(0, 8, summary_text)
pdf.ln(10)

# Add Pie Chart
pdf.image("emotion_pie_chart.png", x=40, w=130)

# Save PDF
pdf_file = 'continuous_emotion_summary_report.pdf'
pdf.output(pdf_file)
print(f"✅ PDF summary report with pie chart saved as '{pdf_file}'")
