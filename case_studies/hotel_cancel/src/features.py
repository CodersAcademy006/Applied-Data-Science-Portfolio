"""Features known at booking time, plus the 'late' ones that arrive after booking."""
import numpy as np
import pandas as pd

TOP_COUNTRIES = 10
NUM = ["lead_time", "log_lead", "nights", "weekend_nights", "week_nights", "adults", "children", "babies", "party", "previous_cancellations",
       "previous_bookings_not_canceled", "is_repeated_guest", "days_in_waiting_list", "adr", "adr_zero", "has_agent", "has_company",
       "arr_month", "arr_week", "arr_dow", "booked_month"]
CAT = ["hotel", "meal", "country_grp", "market_segment", "distribution_channel", "reserved_room_type", "deposit_type", "customer_type"]
LATE_NUM = ["room_changed", "booking_changes", "required_car_parking_spaces", "total_of_special_requests"]


def add_features(df, top_countries=None):
    f = df.copy()
    f["nights"] = f.stays_in_weekend_nights + f.stays_in_week_nights
    f["weekend_nights"], f["week_nights"] = f.stays_in_weekend_nights, f.stays_in_week_nights
    f["party"] = f.adults + f.children + f.babies
    f["log_lead"] = np.log1p(f.lead_time)
    f["adr_zero"] = (f.adr == 0).astype(int)
    f["adr"] = f.adr.clip(0, 400)   # one cap for every split, chosen in notebook 01
    f["arr_month"], f["arr_week"], f["arr_dow"] = f.arrival_date.dt.month, f.arrival_date.dt.isocalendar().week.astype(int), f.arrival_date.dt.day_of_week
    f["booking_date"] = f.arrival_date - pd.to_timedelta(f.lead_time, unit="D")
    f["booked_month"] = f.booking_date.dt.month
    tc = top_countries if top_countries is not None else f.country.value_counts().index[:TOP_COUNTRIES].tolist()
    f["country_grp"] = np.where(f.country.isin(tc), f.country, "Other")
    f["room_changed"] = (f.assigned_room_type != f.reserved_room_type).astype(int)
    for c in CAT: f[c] = f[c].astype("category")
    return f
