"""Create the synthetic sample PDFs in data/sample_docs.

Every organisation, medicine, threshold and procedure here is invented for software
demonstration. Requires reportlab (listed in requirements-dev.txt).
Run: python -m scripts.generate_sample_docs
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUTPUT = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
BANNER = "SYNTHETIC SAMPLE DOCUMENT - FICTIONAL CONTENT - NOT FOR CLINICAL USE"

# filename -> (title, [pages -> [(heading, body)]])
DOCUMENTS = {
    "synthetic_diabetes_followup_pathway.pdf": (
        "Northwind Demo Health: Type 2 Diabetes Follow-up Pathway",
        [
            [
                ("Purpose and scope",
                 "This fictional pathway describes how the Northwind Demo Health clinic schedules "
                 "follow-up for adults with type 2 diabetes. It does not cover pregnancy or "
                 "patients under 18 years of age."),
                ("Review frequency",
                 "Patients whose HbA1c is above the individual target are reviewed every 3 months. "
                 "Patients who have met their target on two consecutive tests are reviewed every "
                 "6 months. The care coordinator books the next visit before the patient leaves."),
                ("HbA1c target",
                 "The default HbA1c target in this demonstration pathway is below 7.0 percent. The "
                 "treating clinician may set a less strict target for frail patients and must "
                 "record the reason in the care plan."),
            ],
            [
                ("Annual screening",
                 "Every patient receives a retinal examination once every 12 months. A foot "
                 "examination is performed at least once every 12 months, and every visit if the "
                 "patient has reduced sensation. Kidney function and urine albumin are checked "
                 "annually."),
                ("Blood pressure",
                 "Blood pressure is measured at every visit. The demonstration target is below "
                 "130/80 mmHg. Two readings are taken five minutes apart and both are recorded."),
            ],
            [
                ("Escalation criteria",
                 "A patient is referred to the specialist team within 2 weeks if HbA1c stays above "
                 "9.0 percent on two consecutive tests despite treatment changes. A new foot ulcer "
                 "requires referral to the foot team within 1 working day."),
                ("Patient education",
                 "Newly diagnosed patients are offered a structured education programme of four "
                 "sessions within 8 weeks of diagnosis. Attendance is recorded by the care "
                 "coordinator."),
            ],
        ],
    ),
    "synthetic_infection_prevention_policy.pdf": (
        "Northwind Demo Health: Infection Prevention and Hand Hygiene Policy",
        [
            [
                ("Hand hygiene moments",
                 "Staff clean their hands before touching a patient, before a clean or aseptic "
                 "procedure, after exposure to body fluid, after touching a patient and after "
                 "touching patient surroundings."),
                ("Technique and duration",
                 "Alcohol-based hand rub is rubbed over all surfaces for at least 20 seconds. "
                 "Washing with soap and water takes at least 40 seconds and is required when hands "
                 "are visibly soiled or after caring for a patient with infectious diarrhoea."),
            ],
            [
                ("Isolation rooms",
                 "A patient with suspected airborne infection is placed in a single room with the "
                 "door closed. Staff entering the room wear a fit-tested respirator. Visitors are "
                 "limited to two at a time and are briefed by the nurse in charge."),
                ("Equipment cleaning",
                 "Shared equipment such as blood pressure cuffs is disinfected between patients. "
                 "The ward keeps a cleaning log that is reviewed weekly by the ward manager."),
            ],
            [
                ("Needlestick injury",
                 "After a needlestick injury, wash the wound with soap and running water, do not "
                 "squeeze or suck it, and report to occupational health within 1 hour. An incident "
                 "form is completed within 24 hours."),
                ("Audit",
                 "Hand hygiene compliance is audited monthly. The demonstration compliance target "
                 "is 90 percent. Wards below target submit an improvement plan within 14 days."),
            ],
        ],
    ),
    "synthetic_discharge_medication_sop.pdf": (
        "Northwind Demo Health: Discharge and Medication Reconciliation SOP",
        [
            [
                ("Admission reconciliation",
                 "A pharmacist or trained clinician completes a medication history within 24 hours "
                 "of admission using at least two sources, one of which should be the patient or "
                 "carer where possible."),
                ("Allergy recording",
                 "Allergies are recorded with the substance, the reaction and the date. An entry of "
                 "unknown allergy status is reviewed before any new medicine is prescribed."),
            ],
            [
                ("Discharge summary",
                 "The discharge summary is sent to the primary care provider within 48 hours of "
                 "discharge. It lists diagnoses, procedures, every medicine started, changed or "
                 "stopped with the reason, and pending test results."),
                ("Follow-up call",
                 "Patients discharged on five or more medicines receive a follow-up telephone call "
                 "from a nurse within 72 hours. The call checks understanding, side effects and "
                 "whether prescriptions were collected."),
            ],
        ],
    ),
    "synthetic_veltazine_monograph.pdf": (
        "Northwind Demo Health: Veltazine (Fictional Medicine) Monograph",
        [
            [
                ("Description",
                 "Veltazine is an imaginary medicine invented for testing document search. It does "
                 "not exist and must never be used to inform treatment."),
                ("Fictional dosing",
                 "The invented adult starting dose is 10 mg once daily. The dose may be increased "
                 "after 2 weeks to a maximum of 40 mg per day. In people aged 65 years or older the "
                 "starting dose is 5 mg once daily."),
            ],
            [
                ("Contraindications",
                 "Veltazine is contraindicated in severe liver impairment and in people with a "
                 "previous allergic reaction to Veltazine."),
                ("Adverse effects and monitoring",
                 "The most frequently listed fictional adverse effects are headache, dry mouth and "
                 "dizziness. Liver function tests are checked before starting and again after "
                 "6 weeks."),
                ("Storage",
                 "Store below 25 degrees Celsius in the original packaging."),
            ],
        ],
    ),
}


def _decorate(canvas, doc) -> None:
    canvas.saveState()
    width, height = A4
    canvas.setFillColor(colors.HexColor("#B42318"))
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawCentredString(width / 2, height - 30, BANNER)
    canvas.setFillColor(colors.grey)
    canvas.setFont("Helvetica", 8)
    canvas.drawCentredString(width / 2, 28, f"Page {doc.page}")
    canvas.restoreState()


def generate(output: Path = OUTPUT) -> list[Path]:
    output.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    written = []
    for filename, (title, pages) in DOCUMENTS.items():
        story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
        for number, sections in enumerate(pages):
            if number:
                story.append(PageBreak())
            for heading, body in sections:
                story += [Paragraph(heading, styles["Heading2"]),
                          Paragraph(body, styles["BodyText"]), Spacer(1, 10)]
        path = output / filename
        SimpleDocTemplate(str(path), pagesize=A4, title=title, author="Synthetic sample",
                          invariant=1).build(story, onFirstPage=_decorate, onLaterPages=_decorate)
        written.append(path)
    return written


if __name__ == "__main__":
    for created in generate():
        print(f"wrote {created}")
