import numpy as np
import librosa


OVERLAP_MS = 80
CROSSFADE_MS = 40


def process_audio(audio, sr=16000, silence_thresh=-60, min_silence_len=250, overlap_ms=OVERLAP_MS):
    """
    Splits an audio signal into segments using a fixed frame size and hop size.

    Parameters:
    - audio (np.ndarray): The audio signal to split.
    - sr (int): The sample rate of the input audio (default is 16000).
    - silence_thresh (int): Silence threshold (default =-60dB)
    - min_silence_len (int): Minimum silence duration (default 250ms).
    - overlap_ms (int): Extra audio kept on each side so merge can crossfade.

    Returns:
    - list of np.ndarray: A list of audio segments.
    - np.ndarray: The intervals where the audio was split.
    """
    frame_length = int(min_silence_len / 1000 * sr)
    hop_length = frame_length // 2
    intervals = librosa.effects.split(
        audio, top_db=-silence_thresh, frame_length=frame_length, hop_length=hop_length
    )
    overlap = max(0, int(float(overlap_ms) / 1000.0 * sr))
    audio_segments = []
    padded = []
    n = int(audio.shape[0])
    for start, end in intervals:
        a = max(0, int(start) - overlap)
        b = min(n, int(end) + overlap)
        audio_segments.append(audio[a:b])
        padded.append((a, b, int(start), int(end)))
    process_audio.last_padded = padded
    process_audio.last_overlap = overlap
    return audio_segments, intervals


def _fit_length(segment, target):
    target = max(0, int(target))
    if target <= 0:
        return segment[:0]
    if len(segment) == target:
        return segment
    if len(segment) > target:
        return segment[:target]
    out = np.zeros(target, dtype=segment.dtype)
    out[: len(segment)] = segment
    return out


def _crossfade(left, right, fade):
    fade = int(max(0, min(fade, len(left), len(right))))
    if fade <= 1:
        return np.concatenate((left, right))
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    mixed = left[-fade:] * (1.0 - ramp) + right[:fade] * ramp
    return np.concatenate((left[:-fade], mixed, right[fade:]))


def merge_audio(audio_segments_org, audio_segments_new, intervals, sr_orig, sr_new):
    """
    Merges audio segments back into a single audio signal, filling gaps with silence.
    Assumes audio segments are already at sr_new. Crossfades overlaps to hide seams.

    Parameters:
    - audio_segments_org (list of np.ndarray): The non-silent audio segments (at sr_orig).
    - audio_segments_new (list of np.ndarray): The non-silent audio segments (at sr_new).
    - intervals (np.ndarray): The intervals used for splitting the original audio.
    - sr_orig (int): The sample rate of the original audio
    - sr_new (int): The sample rate of the model
    Returns:
    - np.ndarray: The merged audio signal with silent gaps restored.
    """
    if not audio_segments_new:
        return np.array([], dtype=np.float32)
    sr_ratio = sr_new / float(sr_orig)
    fade = max(1, int(CROSSFADE_MS / 1000.0 * sr_new))
    padded = getattr(process_audio, "last_padded", None)
    total_orig = int(intervals[-1][1]) if len(intervals) else 0
    if padded:
        total_orig = max(total_orig, int(padded[-1][3]))
    total = max(1, int(round(total_orig * sr_ratio)))
    canvas = np.zeros(total, dtype=np.float32)

    for i, (start, end) in enumerate(intervals):
        converted = np.asarray(audio_segments_new[i], dtype=np.float32).reshape(-1)
        if padded and i < len(padded):
            a, b, core_start, core_end = padded[i]
            expected = max(1, int(round((b - a) * sr_ratio)))
            converted = _fit_length(converted, expected)
            start_new = int(round(a * sr_ratio))
        else:
            expected = max(1, int(round((int(end) - int(start)) * sr_ratio)))
            converted = _fit_length(converted, expected)
            start_new = int(round(int(start) * sr_ratio))
        end_new = min(total, start_new + converted.shape[0])
        piece = converted[: max(0, end_new - start_new)]
        if piece.size == 0:
            continue
        if start_new < 0:
            piece = piece[-start_new:]
            start_new = 0
        region = canvas[start_new : start_new + piece.shape[0]]
        if region.size != piece.shape[0]:
            piece = piece[: region.size]
        occupied = np.abs(region) > 1e-7
        if np.any(occupied):
            fade_n = min(fade, piece.shape[0], int(np.max(np.where(occupied)[0]) + 1))
            if fade_n > 1:
                ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
                mixed = region[:fade_n] * (1.0 - ramp) + piece[:fade_n] * ramp
                canvas[start_new : start_new + fade_n] = mixed
                canvas[start_new + fade_n : start_new + piece.shape[0]] = piece[fade_n:]
            else:
                canvas[start_new : start_new + piece.shape[0]] = np.where(
                    occupied, region, piece
                )
        else:
            canvas[start_new : start_new + piece.shape[0]] = piece

    return canvas
