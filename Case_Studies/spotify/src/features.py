"""Feature table: audio columns only (plus optional genre columns for the ladder in notebook 02)."""
import pandas as pd
from data import AUDIO


def X_audio(df):
    return df[AUDIO].astype(float)


def X_with(df, family=False, genre=False):
    X = X_audio(df)
    if family:
        X["family"] = pd.Categorical(df.family, categories=sorted(df.family.unique()))
    if genre:
        X["genre"] = pd.Categorical(df.track_genre, categories=sorted(df.track_genre.unique()))
    return X
