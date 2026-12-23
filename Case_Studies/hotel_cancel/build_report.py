"""Build reports/report.html and reports/report.pdf from the saved figures, takeaways and results."""
import sys, pathlib
PROJ = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(PROJ), str(PROJ.parents[1])]
from reportkit import Report
rep = Report(PROJ)
TITLE = "Which hotel bookings get cancelled?"
INTRO = ("119,390 hotel bookings (a City Hotel and a Resort Hotel, arrivals July 2015 to August 2017). Practice data: arrivals up to the end of 2016. Final exam: arrivals in 2017, opened once. "
         "Columns that reveal the outcome (reservation_status and its date) are excluded, and so are parking, room-change, booking-change and special-request columns because they are filled in after booking. "
         "Money figures use stated example costs and are assumptions. Nothing here claims that deposits or any other column cause cancellations.")
print(rep.html(TITLE, INTRO)); print(rep.pdf(TITLE, "Applied Data Science Portfolio, case study", INTRO)); print("figures:", rep.count())
