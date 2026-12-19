"""Generate a few fictional sample PDFs for trying the assistant out.

    python scripts/make_sample_pdfs.py            # writes to samples/
"""

from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

SAMPLES = {
    "remote_work_policy.pdf": [
        ("Remote Work Policy", [
            "This policy applies to all full-time employees of Northwind Example Corp. "
            "Employees may work remotely up to three days per week with manager approval.",
            "Remote work requests must be submitted through the HR portal at least five "
            "business days in advance. Fully remote arrangements require VP approval.",
        ]),
        ("Equipment and Security", [
            "The company provides a laptop and a one-time home office stipend of 500 USD. "
            "Employees must connect through the corporate VPN when accessing internal systems.",
            "Confidential documents must not be printed at home. Lost devices must be reported "
            "to IT Security within 24 hours.",
        ]),
    ],
    "expense_reimbursement.pdf": [
        ("Expense Reimbursement Procedure", [
            "Employees are reimbursed for reasonable business expenses. Claims must be filed "
            "within 30 days of the expense date with itemised receipts.",
            "Meals during business travel are reimbursed up to 75 USD per day. Alcohol is not "
            "reimbursable. Economy class is required for flights under six hours.",
        ]),
        ("Approval Limits", [
            "Expenses up to 1,000 USD are approved by the direct manager. Expenses above "
            "1,000 USD additionally require Finance Director approval.",
        ]),
    ],
    "api_platform_runbook.pdf": [
        ("API Platform Incident Runbook", [
            "Severity 1 incidents are customer-facing outages affecting more than 10 percent of "
            "requests. The on-call engineer must acknowledge the page within 5 minutes.",
            "For elevated 5xx error rates, first check the load balancer health dashboard, then "
            "roll back the most recent deployment if it shipped within the last hour.",
        ]),
        ("Escalation", [
            "If a Severity 1 incident is not mitigated within 30 minutes, escalate to the "
            "engineering manager and open a status page incident.",
        ]),
    ],
}


def build(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    for name, sections in SAMPLES.items():
        story = []
        for i, (heading, paras) in enumerate(sections):
            if i:
                story.append(PageBreak())
            story.append(Paragraph(heading, styles["Heading1"]))
            for p in paras:
                story.append(Paragraph(p, styles["BodyText"]))
                story.append(Spacer(1, 8))
        SimpleDocTemplate(str(out_dir / name), pagesize=A4).build(story)
        print(f"wrote {out_dir / name}")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("samples"))
