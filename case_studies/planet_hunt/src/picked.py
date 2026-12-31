"""The report keeps a short list of figures. The notebooks still draw the others; they are just not saved."""
import matplotlib.pyplot as plt
from reportkit import Report

KEEP = {"sky", "gallery_curves", "detrend_example", "red_noise", "verdicts", "periodogram_demo", "snr_flipped", "snr_sde",
        "completeness_development", "detrenders", "test_ablation", "tradeoff", "model_roc", "exam_summary", "exam_invented",
        "agree_period", "recovered_faintest", "missed_why", "reject_second_dip__eclipsing_pair", "reject_same_period_comes_back_after_c",
        "completeness_check", "completeness_map", "ruled_out_10d", "hunt_funnel", "candidate_checks", "candidate_1", "candidate_2"}


class Picked(Report):
    def fig(self, fig, name, takeaway, section=""):
        if name in KEEP:
            super().fig(fig, name, takeaway, section)
        else:
            plt.close(fig)
