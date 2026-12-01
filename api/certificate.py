import time
from html import escape
from typing import Dict, Optional

class QualityCertificateGenerator:
    """
    Renders printable inspection results for a steel surface production batch.
    """
    def generate_html_certificate(
        self,
        stats: Dict,
        batch_id: str = "BATCH-2026-NEU-01",
        station_id: Optional[str] = None,
        seal: Optional[Dict] = None,
    ) -> str:
        date_str = time.strftime("%B %d, %Y", time.gmtime())
        time_str = time.strftime("%H:%M:%S UTC", time.gmtime())
        batch_label = escape(batch_id)
        station_label = escape(station_id) if station_id and station_id != "ALL_STATIONS" else "All stations"
        total = stats.get("total_inspections", 0)
        yield_pct = stats.get("quality_yield_percent", 0.0)
        defect_rate = stats.get("defect_rate_percent", 0.0)
        breakdown = stats.get("defect_class_breakdown", [])
        yield_label = f"{yield_pct}%" if total else "—"
        defect_rate_label = f"{defect_rate}%" if total else "—"

        if not total:
            status_text = "NO INSPECTIONS RECORDED"
            status_color = "#475569"
            badge_bg = "#f1f5f9"
        elif yield_pct >= 95.0:
            status_text = "OBSERVED YIELD AT LEAST 95%"
            status_color = "#16a34a"
            badge_bg = "#dcfce7"
        elif yield_pct >= 80.0:
            status_text = "OBSERVED YIELD BELOW 95%"
            status_color = "#d97706"
            badge_bg = "#fef3c7"
        else:
            status_text = "OBSERVED YIELD BELOW 80%"
            status_color = "#dc2626"
            badge_bg = "#fee2e2"

        breakdown_rows = ""
        for b in breakdown:
            breakdown_rows += f"""
            <tr>
                <td style="padding: 8px 12px; border: 1px solid #e2e8f0; font-weight: 600; text-transform: uppercase;">{escape(str(b.get('class', '')))}</td>
                <td style="padding: 8px 12px; border: 1px solid #e2e8f0; text-align: center;">{b.get('count', 0)}</td>
                <td style="padding: 8px 12px; border: 1px solid #e2e8f0; text-align: center;">{b.get('avg_confidence', 0.0) * 100:.1f}%</td>
            </tr>
            """

        if not breakdown:
            message = "No defect detections recorded in these inspections." if total else "No inspections recorded for this scope."
            breakdown_rows = f'<tr><td colspan="3" style="padding: 12px; text-align: center; color: #64748b;">{message}</td></tr>'

        seal = seal or {}
        seal_status = {
            "verified": "Ledger seal verified",
            "unsealed_updates": "New inspections need to be sealed",
            "verification_failed": "Ledger verification failed",
        }.get(seal.get("status"), "No ledger seal recorded for this scope")
        seal_details = ""
        if seal.get("status") == "verified":
            block_height = int(seal["block_height"])
            block_hash = escape(seal["block_hash"])
            merkle_root = escape(seal["merkle_root"])
            signature = escape(seal["signature"])
            seal_details = f"""
            <div><strong>Block height</strong> #{block_height}</div>
            <div><strong>Block hash</strong> {block_hash}</div>
            <div><strong>Merkle root</strong> {merkle_root}</div>
            <div><strong>HMAC signature</strong> {signature}</div>
            """

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>FactoryEye Quality Inspection Certificate — {batch_label}</title>
    <style>
        body {{
            font-family: 'Helvetica Neue', Arial, sans-serif;
            background: #f8fafc;
            color: #0f172a;
            margin: 0;
            padding: 40px;
        }}
        .certificate {{
            max-width: 800px;
            margin: 0 auto;
            background: #ffffff;
            border: 2px solid #0f172a;
            padding: 40px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.05);
        }}
        .header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 3px solid #0f172a;
            padding-bottom: 20px;
            margin-bottom: 24px;
        }}
        .title {{ font-size: 22px; font-weight: 800; letter-spacing: -0.5px; }}
        .subtitle {{ font-size: 13px; color: #64748b; margin-top: 4px; }}
        .badge {{
            padding: 8px 16px;
            border-radius: 6px;
            font-weight: 700;
            font-size: 13px;
            background: {badge_bg};
            color: {status_color};
            border: 1px solid {status_color};
            display: inline-block;
            margin-bottom: 24px;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 16px;
            margin-bottom: 24px;
        }}
        .card {{
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 16px;
            text-align: center;
        }}
        .card-val {{ font-size: 22px; font-weight: 800; margin-bottom: 4px; }}
        .card-lbl {{ font-size: 11px; color: #64748b; text-transform: uppercase; font-weight: 600; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            margin-top: 12px;
        }}
        th {{
            background: #f1f5f9;
            padding: 10px 12px;
            text-align: left;
            border: 1px solid #e2e8f0;
            font-weight: 700;
        }}
        .crypto-box {{
            background: #f8fafc;
            border: 1px dashed #64748b;
            border-radius: 6px;
            padding: 12px;
            margin-top: 24px;
            font-family: monospace;
            font-size: 11px;
            color: #334155;
            line-height: 1.5;
        }}
        .footer {{
            margin-top: 32px;
            padding-top: 20px;
            border-top: 1px solid #e2e8f0;
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 11px;
            color: #64748b;
        }}
        @media print {{
            body {{ padding: 0; background: white; }}
            .certificate {{ box-shadow: none; border: none; padding: 20px; }}
            .no-print {{ display: none; }}
        }}
    </style>
</head>
<body>
    <div class="certificate">
        <div class="header">
            <div>
                <div class="title">FactoryEye Quality Inspection Certificate</div>
                <div class="subtitle">Batch inspection results and evidence verification</div>
            </div>
            <div style="text-align: right; font-size: 12px; color: #64748b;">
                <div><strong>Date:</strong> {date_str}</div>
                <div><strong>Time:</strong> {time_str}</div>
                <div><strong>Batch:</strong> {batch_label}</div>
                <div><strong>Station:</strong> {station_label}</div>
            </div>
        </div>

        <div class="badge">
            STATUS: {status_text}
        </div>

        <div class="grid">
            <div class="card">
                <div class="card-val">{total}</div>
                <div class="card-lbl">Total Samples Inspected</div>
            </div>
            <div class="card">
                <div class="card-val">{yield_label}</div>
                <div class="card-lbl">Quality Yield Rate</div>
            </div>
            <div class="card">
                <div class="card-val" style="color: {status_color};">{defect_rate_label}</div>
                <div class="card-lbl">Inspections with Detections</div>
            </div>
        </div>

        <h3 style="font-size: 14px; text-transform: uppercase; margin-top: 28px;">Defect Classification Breakdown</h3>
        <table>
            <thead>
                <tr>
                    <th>Defect Category</th>
                    <th style="text-align: center;">Incident Count</th>
                    <th style="text-align: center;">Mean Confidence</th>
                </tr>
            </thead>
            <tbody>
                {breakdown_rows}
            </tbody>
        </table>

        <!-- Cryptographic Provenance Seal Box -->
        <div class="crypto-box">
            <div style="font-weight: 700; color: #0f172a; margin-bottom: 4px; display: flex; justify-content: space-between;">
                <span>Quality audit ledger</span>
                <span>{seal_status}</span>
            </div>
            {seal_details}
        </div>

        <div class="footer">
            <div>
                <div><strong>Inspection System:</strong> FactoryEye AI Platform v1.0.0</div>
            </div>
        </div>

        <div class="no-print" style="margin-top: 30px; text-align: center;">
            <button onclick="window.print()" style="background: #0f172a; color: white; border: none; padding: 10px 24px; font-weight: 700; border-radius: 6px; cursor: pointer;">🖨️ Print Certificate</button>
        </div>
    </div>
</body>
</html>
"""
        return html

certificate_generator = QualityCertificateGenerator()
