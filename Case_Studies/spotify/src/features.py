"""Feature table: audio columns only (plus optional genre columns for the ladder in notebook 02).
Category lists are fixed so a table built from the exam rows has exactly the same categories as one built from dev rows."""
import pandas as pd
from data import AUDIO
from families import FAMILIES, FAMILY_OF

FAM_CATS, GENRE_CATS = list(FAMILIES), sorted(FAMILY_OF)


def X_audio(df):
    return df[AUDIO].astype(float)


def X_with(df, family=False, genre=False):
    X = X_audio(df)
    if family:
        X["family"] = pd.Categorical(df.family, categories=FAM_CATS)
    if genre:
        X["genre"] = pd.Categorical(df.track_genre, categories=GENRE_CATS)
    return X
