"""Genre families built by hand from the genre names (the dataset has no family column).
A genre belongs to exactly one family. The mapping is a judgement call; notebook 01 tests whether it matches the audio."""
FAMILIES = {
    "rock": ["alt-rock", "alternative", "grunge", "hard-rock", "psych-rock", "punk", "punk-rock", "rock", "rock-n-roll",
             "rockabilly", "indie", "emo", "goth", "british", "guitar", "j-rock"],
    "metal": ["black-metal", "death-metal", "grindcore", "heavy-metal", "metal", "metalcore", "hardcore", "industrial"],
    "electronic": ["chicago-house", "deep-house", "house", "progressive-house", "detroit-techno", "minimal-techno", "techno",
                   "trance", "edm", "electro", "electronic", "dubstep", "drum-and-bass", "breakbeat", "idm", "hardstyle",
                   "club", "dance", "garage", "trip-hop", "dub", "groove"],
    "pop": ["pop", "indie-pop", "power-pop", "synth-pop", "pop-film", "party", "happy", "romance", "disco"],
    "asian_pop": ["cantopop", "mandopop", "k-pop", "j-pop", "j-idol", "j-dance", "anime", "malay", "indian"],
    "latin": ["latin", "latino", "spanish", "salsa", "samba", "pagode", "sertanejo", "forro", "mpb", "brazil", "reggaeton", "tango"],
    "world": ["afrobeat", "world-music", "iranian", "turkish", "french", "german", "swedish", "reggae", "dancehall", "ska"],
    "urban": ["hip-hop", "r-n-b", "soul", "funk", "gospel"],
    "roots": ["blues", "bluegrass", "country", "folk", "honky-tonk", "acoustic", "singer-songwriter", "songwriter"],
    "classical_jazz": ["jazz", "classical", "opera", "piano", "show-tunes"],
    "calm": ["ambient", "chill", "sleep", "study", "new-age", "sad"],
    "kids_fun": ["children", "kids", "disney", "comedy"],
}
FAMILY_OF = {g: f for f, gs in FAMILIES.items() for g in gs}
assert len(FAMILY_OF) == sum(len(v) for v in FAMILIES.values()), "a genre sits in two families"
COLORS = dict(zip(FAMILIES, ["#e45756", "#4d4d4d", "#4c78a8", "#f58518", "#b279a2", "#54a24b", "#9d7660", "#eeca3b", "#72b7b2", "#ff9da6", "#79706e", "#bab0ac"]))
