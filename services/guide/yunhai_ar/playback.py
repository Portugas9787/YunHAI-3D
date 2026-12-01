"""Select the animation position from the guide and voice playback clocks."""


def guide_playback(stamp, duration, intro_start, reply_start=-1., reply_end=-1.):
    if reply_start >= 0. and (reply_end < 0. or reply_end > intro_start):
        speaking = reply_end < 0.
        position = ((stamp if speaking else reply_end) - reply_start) % duration
        phase = "speaking" if speaking else "holding"
    else:
        position = min(stamp - intro_start, duration)
        phase = "playing" if position < duration else "holding"
    return {
        "position_s": position,
        "duration_s": duration,
        "phase": phase,
    }
