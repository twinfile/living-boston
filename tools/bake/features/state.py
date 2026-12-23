"""Shared bake host and bridge constants."""

H = None
DECK_HOLD = 8.0
DECK_GRADE = 0.06
JOIN_M = 8.5
SPAN_KINDS = {'suspension', 'cable-stayed', 'self-anchored_suspension', 'simple-suspension'}

def bind(host):
    global H
    H = host
    return H
