"""Feature groups. Each group is a named idea so notebook 02 can add or remove whole ideas and see what each one buys."""
import numpy as np
import pandas as pd

GROUPS = {
    "plain": ["is_transfer", "amount", "hour"],                                         # what a quick look at the row gives, no balances
    "balances": ["old_orig", "new_orig", "old_dest", "new_dest"],                       # the four balance columns as they come
    "consistency": ["err_orig", "err_dest", "emptied", "amount_eq_old", "dest_zero_old", "dest_zero_new", "dest_zero_both"],
    "network": ["dest_n_past", "dest_amt_past", "dest_fraud_past", "orig_n_past", "dest_new", "amt_vs_dest_mean"],
}
LADDER = [("plain", ["plain"]), ("+ balances", ["plain", "balances"]), ("+ consistency", ["plain", "balances", "consistency"]),
          ("+ network", ["plain", "balances", "consistency", "network"])]
HONEST = ["plain", "network"]            # the set used when the balance columns are treated as suspect (no balance column at all)


def feats(groups):
    return [c for g in groups for c in GROUPS[g]]


def add_model_cols(d):
    """Derived columns. Everything uses only the row itself plus the past-only columns built in data.add_past_features."""
    d = d.copy()
    d["is_transfer"] = (d.type == "TRANSFER").astype("int8")
    d["err_orig"] = d.old_orig - d.amount - d.new_orig          # 0 when the sender's books add up
    d["err_dest"] = d.old_dest + d.amount - d.new_dest          # 0 when the receiver's books add up
    d["emptied"] = ((d.old_orig > 0) & (d.new_orig == 0)).astype("int8")
    d["amount_eq_old"] = (np.isclose(d.amount, d.old_orig) & (d.old_orig > 0)).astype("int8")
    d["dest_zero_old"] = (d.old_dest == 0).astype("int8")
    d["dest_zero_new"] = (d.new_dest == 0).astype("int8")
    d["dest_zero_both"] = ((d.old_dest == 0) & (d.new_dest == 0)).astype("int8")
    d["dest_new"] = (d.dest_n_past == 0).astype("int8")
    d["amt_vs_dest_mean"] = np.where(d.dest_n_past > 0, d.amount / (d.dest_amt_past / d.dest_n_past.clip(lower=1)), 0.0)
    return d

# Columns that only exist AFTER the transaction clears (they use the new balances). A live fraud screen cannot see them.
POST = ["new_orig", "new_dest", "err_orig", "err_dest", "emptied", "dest_zero_new", "dest_zero_both"]
ALL = feats(["plain", "balances", "consistency", "network"])
PRE = [c for c in ALL if c not in POST]                         # everything a screen could know before the money moves
NOBAL = feats(HONEST)                                           # no balance column at all
READABLE = ["amount", "is_transfer", "hour", "old_orig", "amount_eq_old", "dest_zero_old", "dest_new", "dest_n_past", "dest_fraud_past"]
