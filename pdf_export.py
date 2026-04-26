"""pdf_export.py – Generate a styled PDF performance report for a selected player."""

from fpdf import FPDF
import tempfile, os, io
from datetime import datetime

# ── Colour palette ─────────────────────────────────────────────────
NAVY   = (26, 58, 107)
ORANGE = (232, 135, 26)
WHITE  = (255, 255, 255)
LIGHT  = (235, 242, 250)
DARK   = (30, 30, 30)
GREY   = (100, 100, 100)


class IPLReport(FPDF):
    def header(self):
        # Navy header bar
        self.set_fill_color(*NAVY)
        self.rect(0, 0, 210, 18, "F")
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(*WHITE)
        self.set_xy(10, 4)
        self.cell(0, 10, "IPL Player Performance Analytics  |  Uttaranchal University BCA-VI", ln=False)
        self.set_xy(150, 4)
        self.set_font("Helvetica", "", 9)
        self.cell(0, 10, f"Generated: {datetime.now().strftime('%d %b %Y')}", ln=False)
        self.set_text_color(*DARK)
        self.ln(20)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*GREY)
        self.cell(0, 10, f"Page {self.page_no()} | IPL Analytics Dashboard | Data: Kaggle (iamsouravbanerjee)", 0, 0, "C")

    def section_title(self, title: str):
        self.set_fill_color(*ORANGE)
        self.set_text_color(*WHITE)
        self.set_font("Helvetica", "B", 11)
        self.rect(self.get_x(), self.get_y(), 190, 8, "F")
        self.cell(190, 8, f"  {title}", ln=True, fill=False)
        self.set_text_color(*DARK)
        self.ln(2)

    def kpi_box(self, x, y, w, h, label, value, sub=""):
        # Box bg
        self.set_fill_color(*LIGHT)
        self.rect(x, y, w, h, "F")
        # Orange top accent
        self.set_fill_color(*ORANGE)
        self.rect(x, y, w, 1.5, "F")
        # Value
        self.set_xy(x + 2, y + 3)
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(*NAVY)
        self.cell(w - 4, 8, str(value), align="C")
        # Label
        self.set_xy(x + 2, y + 12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*GREY)
        self.cell(w - 4, 5, label, align="C")
        if sub:
            self.set_xy(x + 2, y + 17)
            self.set_font("Helvetica", "I", 7)
            self.cell(w - 4, 4, sub, align="C")
        self.set_text_color(*DARK)

    def data_table(self, headers, rows, col_widths):
        # Header row
        self.set_fill_color(*NAVY)
        self.set_text_color(*WHITE)
        self.set_font("Helvetica", "B", 9)
        for h, w in zip(headers, col_widths):
            self.cell(w, 7, h, border=0, fill=True, align="C")
        self.ln()
        # Data rows
        self.set_font("Helvetica", "", 9)
        fill = False
        for row in rows:
            self.set_fill_color(*(LIGHT if fill else WHITE))
            self.set_text_color(*DARK)
            for val, w in zip(row, col_widths):
                self.cell(w, 6, str(val), border=0, fill=True, align="C")
            self.ln()
            fill = not fill
        self.ln(3)


def generate_player_report(
    player: str,
    bat_season: "pd.DataFrame | None",
    bowl_season: "pd.DataFrame | None",
    bat_career: "pd.DataFrame | None",
    bowl_career: "pd.DataFrame | None",
    mvp_rank: int = None,
    bat_score: float = None,
    bowl_score: float = None,
) -> bytes:
    """
    Returns PDF bytes for the given player's performance report.
    Pass None for bat/bowl frames if the player is pure batsman/bowler.
    """
    pdf = IPLReport(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # ── Player name banner ─────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*NAVY)
    pdf.cell(0, 12, player, ln=True, align="C")
    # Team & role
    role = ""
    team = ""
    if bat_career is not None and not bat_career.empty:
        row = bat_career[bat_career["Player"] == player].iloc[0]
        role = row.get("Role", "")
        team = row.get("Team", "")
    elif bowl_career is not None and not bowl_career.empty:
        row = bowl_career[bowl_career["Player"] == player].iloc[0]
        role = row.get("Role", "")
        team = row.get("Team", "")
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(*GREY)
    pdf.cell(0, 7, f"{team}  |  {role}  |  IPL 2008 – 2023", ln=True, align="C")
    pdf.ln(4)

    # ── KPI boxes ─────────────────────────────────────────────────
    pdf.section_title("Career Highlights")
    start_x, y = 10, pdf.get_y() + 1
    box_w, box_h = 37, 24

    kpis_bat = []
    kpis_bowl = []

    if bat_career is not None and not bat_career.empty:
        r = bat_career[bat_career["Player"] == player]
        if not r.empty:
            r = r.iloc[0]
            kpis_bat = [
                ("Total Runs", int(r.get("Runs", 0)), ""),
                ("Batting Avg", r.get("Average", 0), "runs/dismissal"),
                ("Strike Rate", r.get("StrikeRate", 0), "runs per 100 balls"),
                ("50s / 100s", f"{int(r.get('Fifties',0))}/{int(r.get('Hundreds',0))}", ""),
                ("Sixes", int(r.get("Sixes", 0)), "career"),
            ]

    if bowl_career is not None and not bowl_career.empty:
        b = bowl_career[bowl_career["Player"] == player]
        if not b.empty:
            b = b.iloc[0]
            kpis_bowl = [
                ("Wickets", int(b.get("Wickets", 0)), "career"),
                ("Economy", b.get("Economy", 0), "runs/over"),
                ("Bowl Avg", round(b.get("BowlingAvg", 0) or 0, 2), "runs/wicket"),
            ]

    all_kpis = kpis_bat[:5] + kpis_bowl[:3]
    for i, (label, val, sub) in enumerate(all_kpis[:5]):
        pdf.kpi_box(start_x + i * (box_w + 2), y, box_w, box_h, label, val, sub)
    pdf.set_y(y + box_h + 4)

    if len(all_kpis) > 5:
        y2 = pdf.get_y()
        for i, (label, val, sub) in enumerate(all_kpis[5:]):
            pdf.kpi_box(start_x + i * (box_w + 2), y2, box_w, box_h, label, val, sub)
        pdf.set_y(y2 + box_h + 6)

    pdf.ln(2)

    # ── Batting season table ───────────────────────────────────────
    if bat_season is not None and not bat_season.empty:
        ps = bat_season[bat_season["Player"] == player].sort_values("Season")
        if not ps.empty:
            pdf.section_title("Season-by-Season Batting Statistics")
            headers = ["Season", "Matches", "Innings", "Runs", "HS", "Average", "SR", "50s", "100s", "6s"]
            col_widths = [20, 17, 17, 17, 15, 22, 18, 14, 14, 16]
            rows = []
            for _, row in ps.iterrows():
                rows.append([
                    int(row["Season"]), int(row["Matches"]), int(row["Innings"]),
                    int(row["Runs"]), int(row["HS"]),
                    row["Average"], row["StrikeRate"],
                    int(row["50s"]), int(row["100s"]), int(row["6s"])
                ])
            pdf.data_table(headers, rows, col_widths)

    # ── Bowling season table ───────────────────────────────────────
    if bowl_season is not None and not bowl_season.empty:
        ps = bowl_season[bowl_season["Player"] == player].sort_values("Season")
        if not ps.empty:
            pdf.section_title("Season-by-Season Bowling Statistics")
            headers = ["Season", "Matches", "Overs", "Wickets", "Economy", "BowlingAvg", "BBI"]
            col_widths = [22, 22, 22, 24, 28, 30, 22]
            rows = []
            for _, row in ps.iterrows():
                rows.append([
                    int(row["Season"]), int(row["Matches"]),
                    row["Overs"], int(row["Wickets"]),
                    row["Economy"],
                    round(row["BowlingAvg"], 2) if row["BowlingAvg"] else "–",
                    row["BBI"]
                ])
            pdf.data_table(headers, rows, col_widths)

    # ── Ranking section ────────────────────────────────────────────
    pdf.section_title("Analytics Scores & Ranking")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*DARK)
    if bat_score is not None:
        pdf.cell(0, 7, f"  Batting Composite Score  :  {bat_score:.2f} / 100", ln=True)
    if bowl_score is not None:
        pdf.cell(0, 7, f"  Bowling Composite Score  :  {bowl_score:.2f} / 100", ln=True)
    if mvp_rank is not None:
        pdf.cell(0, 7, f"  Overall MVP Rank (All Players)  :  #{mvp_rank}", ln=True)
    pdf.ln(4)

    # ── Footer note ────────────────────────────────────────────────
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(*GREY)
    pdf.cell(0, 6,
        "Disclaimer: Data is synthetically generated for academic purposes, modelled on the Kaggle IPL dataset.",
        ln=True, align="C")

    buf = io.BytesIO()
    pdf_bytes = pdf.output()
    return bytes(pdf_bytes)
