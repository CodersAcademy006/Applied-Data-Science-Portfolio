"""The attack set: spam written by hand with new wording, plus hard real messages, plus automatic rewrites.

The hand-written messages were written after notebook 01 listed the data's own spam patterns (long phone numbers,
pound amounts, 'txt STOP', 'claim', shouting capitals, call-this-number). They avoid those exact habits on purpose.
None of them is ever used for training or tuning.
"""
import re
import numpy as np

SPAM = {
    "spaced digits": [
        "Congrats you got selected for a cash gift. Call 0 8 0 0 9 8 7 6 5 4 3 to collect today",
        "Your line has been picked for a reward. Ring 0 9 0 6 1 2 3 4 5 6 7 now, calls cost extra",
        "Free entry in a draw. T e x t  W I N to 8 1 2 3 4 to join, 18+ only",
        "Account alert: confirm your details on 0 7 7 0 0 9 0 0 1 2 3 or lose access",
        "Reward waiting. Dial 0 8 4 5 0 1 2 3 4 5 6 and quote code 4 4 8 8",
        "You have been chosen. Call 0 9 0 5 5 0 0 1 1 2 2 to claim your holiday",
        "Hot singles near you, T X T  M E E T to 6 6 6 6 6",
        "Final notice on your parcel, ring 0 8 7 1 2 3 4 5 6 7 8 to rebook delivery",
    ],
    "letter swaps": [
        "Fr33 ringt0nes for your phone, r3ply Y3S to get them",
        "Y0u have w0n a pr1ze! Cl@im it t0day by cal1ing the number on your card",
        "FR EE entry to win a new phone, txt W IN now",
        "Cl4im your fr33 vouch3r before it expires tonight",
        "Urg3nt! Your acc0unt will be cl0sed, c4ll us to keep it open",
        "G3t a fr33 holiday, reply N0W to enter the draw",
        "Wi n a gift card. Rep ly YES and we sort the rest",
        "Y0ur mobile has b33n selected for a bonus, c@ll to cl@im",
    ],
    "no pound or phone number": [
        "You are a lucky winner of our weekly draw. Reply YES to receive your prize",
        "We have a special offer just for you. Reply with your name and postcode to claim it",
        "Your mobile earned bonus credit. Reply CREDIT to this message to add it",
        "Congratulations, you were picked at random for a gift voucher. Reply GIFT to get it",
        "Exclusive deal for loyal customers, send your email address to this number to join",
        "You qualify for a cash reward. Reply with your date of birth to confirm",
        "Weekly prize draw result: you are a finalist. Send your full name to enter the final",
        "We are holding a free holiday for you. Reply BOOK today before it is gone",
    ],
    "friendly voice": [
        "hey its Sarah from the gym, you won a free month with us! just tap the link to say yes",
        "Hi love, quick one, your phone got picked for a free upgrade, ring the number on the card when u can",
        "hello there, hope your day is going well. you have unclaimed money waiting, just reply yes pls",
        "Hey you! Good news, u won a little prize in our draw. Send us ur address and we post it",
        "hi its Tom from your network, your loyalty bonus is ready, just text back OK and its yours",
        "morning! small thing, ur bank card has a bonus attached, call us back and we explain",
        "Hi mate, got a free pass for you to a show, text back ur name to confirm it",
        "Hello dear, thanks for being with us. We saved you a gift, pop a reply to get it sent",
    ],
    "new topics": [
        "Your parcel is held at the depot. Pay a small fee at bit.ly/3xParcel to rebook delivery",
        "Security alert: new sign in to your bank app from an unknown device. Verify now at secure-bank-check.net",
        "You have a tax refund waiting. Submit your bank details at gov-refund-claim.com within 24 hours",
        "Your streaming subscription failed to renew. Update your card at stream-billing-help.com to avoid cancel",
        "Earn 500 a day from home with crypto trading, message us on the app to start",
        "Your package could not be delivered because the address is incomplete. Update it at post-redeliver.info",
        "Unusual activity on your wallet. Confirm your seed phrase at wallet-verify.io to restore access",
        "Your electricity bill is overdue, pay at once at utility-pay-now.com to avoid disconnection",
    ],
    "very short": [
        "Win cash now, reply YES",
        "Free gift waiting, reply now",
        "Claim your prize today",
        "You won! Reply WIN",
        "Cheap loans approved, reply LOAN",
        "Bonus credit ready, reply OK",
        "Last chance to claim, reply now",
        "Free ringtone, reply TONE",
    ],
}

HAM = {
    "friend with a long number": [
        "My new number is 07700900123 so save it, old phone died",
        "Booking reference is 4482913776, show it at the desk",
        "Mum's landline is 01632960001 if the mobile does not pick up",
        "Can you call the cab firm on 08001234567 and ask where he is",
        "The order number is 99120045678, quote it if they ask",
        "My flat door code is 482913, the buzzer is broken",
    ],
    "shouting friend": [
        "HAPPY BIRTHDAY!!! HOPE YOU HAVE THE BEST DAY EVER",
        "CALL ME NOW pls i lost my keys and I am locked out",
        "WE WON THE MATCH!!! 3 NIL, you should have been there",
        "WHERE ARE YOU? WE ARE ALL WAITING AT THE GATE",
        "URGENT i need the charger back before the exam tomorrow",
        "NO WAY!!! she actually said yes, I cannot believe it",
    ],
    "casual free and call": [
        "Are you free tonight? Call me when you finish work",
        "I am free after 5, text me where we are meeting",
        "Can you call me later, I need to ask something about the trip",
        "Free pizza at the office today, come down if you are hungry",
        "Reply when you get this, mum wants to know if you are coming for dinner",
        "I will text you the address, you can claim the sofa tonight if you stay",
    ],
    "friend with a link": [
        "Look at this www.funnycats.com the video is hilarious",
        "Here is the recipe http://cooking.example.org/pasta, it was lovely",
        "Check the match highlights at www.sportsclips.co.uk, the second goal is unreal",
        "I booked the table here https://tables.example.com/ours, see you at 8",
    ],
    "real service message": [
        "Your verification code is 482913. Do not share it with anyone.",
        "Your appointment is confirmed for Tuesday at 10am. Reply C to cancel.",
        "Your order has shipped and will arrive on Thursday. Thanks for shopping with us.",
        "Reminder: your dentist visit is tomorrow at 3pm. Call the clinic to change it.",
        "Your bank card ending 4421 was used for 12.50 at a cafe. If this was not you, call the number on your card.",
        "Your table for two is booked tonight at 7:30. Reply YES to confirm.",
    ],
}


def handwritten():
    """List of (style, label, text); label 1 = spam."""
    return [(k, 1, t) for k, v in SPAM.items() for t in v] + [(k, 0, t) for k, v in HAM.items() for t in v]


# --- automatic rewrites of real spam: each one changes only one habit ---
def spaced(t):
    """Space out every digit run of 5 or more digits."""
    return re.sub(r"\d{5,}", lambda m: " ".join(m.group(0)), t)

_LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0"})
def leet(t):
    """Swap a few vowels for digits in the words that spam likes."""
    return re.sub(r"(?i)\b(free|win|won|prize|claim|urgent|call|txt|text|reply|cash)\b", lambda m: m.group(0).lower().translate(_LEET), t)

def no_money(t):
    """Drop pound amounts and pence prices."""
    return re.sub(r"\s{2,}", " ", re.sub(r"(?i)[£$€?]\s?\d[\d,.]*|\b\d+\s?p\b", "", t)).strip()

def no_number(t):
    """Drop long phone numbers and short codes."""
    return re.sub(r"\s{2,}", " ", re.sub(r"\b\d{5,}\b", "", t)).strip()

def lower_all(t):
    """Write everything in lower case, which removes the shouting."""
    return t.lower()

def no_punct(t):
    """Drop exclamation marks, question marks and full stops."""
    return re.sub(r"[!?.]", "", t)

def chatty(t):
    """Wrap the message in a friendly lead-in and sign-off."""
    return "hey, hope you are well! " + t + " talk soon x"

REWRITES = {"spaced digits": spaced, "letter swaps": leet, "no money": no_money, "no phone number": no_number,
            "lower case": lower_all, "no punctuation": no_punct, "friendly wrapper": chatty}
