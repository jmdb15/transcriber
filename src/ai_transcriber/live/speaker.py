"""Cheap speaker-change detection for live windows.

Full diarization (pyannote, whisperx) needs an extra model download and seconds of
compute per window, which a live loop that emits every ~1-3 s cannot afford. The
decision this module has to make is much smaller: was the voice in this window the
same person as in the previous windows, so that a line break can mark a new speaker?

The signature has two parts:

* the mean log-spectrum of the loud frames, with its own mean removed. Removing the
  mean cancels microphone gain, so the same voice recorded louder or softer still
  matches, and what remains is vocal-tract (formant) shape.
* the median fundamental frequency of the window and its spread, in octaves. Pitch is
  the loudest cue when the voices are of different registers, and it does not depend on
  which vowels happen to be in the window.

Comparing a window's signature with the running centroid of the current speaker by
cosine distance gives a decision in a few milliseconds with numpy alone.

This is not identity recognition and does not name anyone. Two similar voices can pass
for one another, and one voice can drift with pitch, distance from the microphone or
excitement, so the failure mode is a missing or an extra line break, never lost or
altered text.
"""

from __future__ import annotations

import numpy as np

#: Frequency band edges for the spectral signature (Hz). Speech energy lives here and
#: the top edge stays below the 8 kHz Nyquist limit of 16 kHz capture.
BAND_LOW_HZ = 100.0
BAND_HIGH_HZ = 4000.0
BAND_COUNT = 24
#: Analysis window and hop for the spectrum.
FRAME_SECONDS = 0.025
HOP_SECONDS = 0.010
#: Pitch analysis frame and the range of human voices searched.
PITCH_FRAME_SECONDS = 0.040
PITCH_LOW_HZ = 60.0
PITCH_HIGH_HZ = 350.0
#: Windows shorter than this carry too few frames to describe a voice reliably, so
#: they inherit the current speaker instead of forcing a decision.
MIN_SIGNATURE_SECONDS = 0.60
#: Bands further than this below the loudest band are clipped to that floor. An empty
#: band (a voice with no energy below 150 Hz) must not outweigh every other band.
SPECTRUM_RANGE_DB = 40.0
#: Frames within this many dB of the loudest frame in the window are treated as voiced.
VOICED_RANGE_DB = 25.0
#: Centre of the pitch range in octaves (log2 Hz), so the pitch dimensions carry a
#: comparable weight to the spectral ones after both blocks are normalised.
PITCH_CENTRE_OCTAVES = 6.6
#: Cosine distance above which a window is judged to be a different speaker. Measured
#: on this machine: windows of one voice stay below ~0.10, while a clear change of
#: speaker (different register or vocal tract) is above ~0.30. The threshold sits in
#: the gap, closer to the same-speaker side so a real change is not missed.
SPEAKER_CHANGE_DISTANCE = 0.18
#: How much one same-speaker window is allowed to move the speaker centroid. Small, so a
#: single odd window (a cough, music, a raised voice) cannot redefine the speaker.
CENTROID_ADAPTATION = 0.15


def _spectrum_frames(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude spectra of overlapping frames, and each frame's level in dBFS."""
    data = np.asarray(samples, dtype=np.float32).ravel()
    frame = max(16, int(sample_rate * FRAME_SECONDS))
    hop = max(1, int(sample_rate * HOP_SECONDS))
    if data.size < frame:
        return np.zeros((0, frame // 2 + 1), dtype=np.float32), np.zeros(0)

    count = 1 + (data.size - frame) // hop
    index = np.arange(frame)[None, :] + hop * np.arange(count)[:, None]
    frames = data[index] * np.hanning(frame)[None, :]
    spectra = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    with np.errstate(divide="ignore"):
        db = 20.0 * np.log10(np.maximum(rms, 1e-10))
    return spectra, db


def _band_energies(spectra: np.ndarray, sample_rate: int) -> np.ndarray:
    """Mean power in log-spaced bands, one column per band."""
    bins = spectra.shape[1]
    edges = np.geomspace(BAND_LOW_HZ, BAND_HIGH_HZ, BAND_COUNT + 1)
    freqs = np.fft.rfftfreq(max(2, (bins - 1) * 2), d=1.0 / sample_rate)
    bands = np.zeros((spectra.shape[0], BAND_COUNT), dtype=np.float32)
    for number in range(BAND_COUNT):
        selected = (freqs >= edges[number]) & (freqs < edges[number + 1])
        if not selected.any():
            bands[:, number] = 0.0
            continue
        bands[:, number] = np.mean(spectra[:, selected] ** 2, axis=1)
    return bands


def _frame_pitch(frame: np.ndarray, sample_rate: int) -> float | None:
    """Fundamental frequency of one frame by normalised autocorrelation, or ``None``."""
    data = frame - float(frame.mean())
    energy = float(np.dot(data, data))
    if energy <= 0.0:
        return None
    slow = max(2, int(sample_rate / PITCH_HIGH_HZ))
    fast = min(data.size - 2, int(sample_rate / PITCH_LOW_HZ))
    if fast <= slow:
        return None
    correlations = np.correlate(data, data, mode="full")[data.size - 1 :]
    if correlations[slow:fast + 1].size == 0:
        return None
    candidate = correlations[slow : fast + 1] / energy
    best = int(np.argmax(candidate))
    if candidate[best] < 0.45:
        return None
    lag = slow + best
    # Parabolic refinement: the true peak usually falls between two integer lags.
    if 0 < lag < correlations.size - 1:
        previous, current, following = correlations[lag - 1], correlations[lag], correlations[lag + 1]
        denominator = previous - 2.0 * current + following
        if abs(denominator) > 1e-12:
            lag += 0.5 * (previous - following) / denominator
    if lag <= 0:
        return None
    return float(sample_rate / lag)


def pitch_track(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Fundamental frequency of each voiced frame, in Hz."""
    data = np.asarray(samples, dtype=np.float32).ravel()
    frame = max(64, int(sample_rate * PITCH_FRAME_SECONDS))
    hop = max(1, int(sample_rate * HOP_SECONDS))
    if data.size < frame:
        return np.zeros(0)
    count = 1 + (data.size - frame) // hop
    levels = np.array(
        [
            20.0 * np.log10(max(float(np.sqrt(np.mean(data[start : start + frame] ** 2))), 1e-10))
            for start in range(0, hop * count, hop)
        ]
    )
    voiced = levels >= max(float(levels.max()) - VOICED_RANGE_DB, -55.0)
    pitches = [
        value
        for value, use in zip(
            (_frame_pitch(data[start : start + frame], sample_rate) for start in range(0, hop * count, hop)),
            voiced,
        )
        if use and value is not None
    ]
    return np.array(pitches, dtype=np.float32)


def voice_signature(samples: np.ndarray, sample_rate: int) -> np.ndarray | None:
    """A unit-length description of the voice in ``samples``, or ``None``.

    ``None`` means the window is too short or too quiet to judge: the caller should keep
    the current speaker rather than invent a change.
    """
    data = np.asarray(samples, dtype=np.float32).ravel()
    if data.size < int(MIN_SIGNATURE_SECONDS * sample_rate):
        return None
    spectra, db = _spectrum_frames(data, sample_rate)
    if spectra.shape[0] < 8:
        return None
    voiced = db >= max(np.max(db) - VOICED_RANGE_DB, -60.0)
    if int(np.count_nonzero(voiced)) < 8:
        return None
    bands = _band_energies(spectra[voiced], sample_rate)
    log_bands = np.log10(np.maximum(bands.mean(axis=0), 1e-12))
    log_bands = np.maximum(log_bands, float(log_bands.max()) - SPECTRUM_RANGE_DB / 20.0)
    spectrum = log_bands - log_bands.mean()
    spectrum_norm = float(np.linalg.norm(spectrum))
    if spectrum_norm < 1e-6:
        return None
    parts = [spectrum / spectrum_norm]

    # Always the same width: a window whose pitch could not be measured contributes a
    # zero pitch block rather than changing the shape of the signature.
    pitch = np.zeros(2, dtype=np.float64)
    pitches = pitch_track(data, sample_rate)
    if pitches.size >= 3:
        octaves = np.log2(pitches)
        median = float(np.median(octaves))
        spread = float(np.median(np.abs(octaves - median)))
        pitch = np.array([median - PITCH_CENTRE_OCTAVES, 3.0 * spread])
        norm = float(np.linalg.norm(pitch))
        if norm > 1e-6:
            pitch = pitch / norm
        else:
            pitch = np.zeros(2, dtype=np.float64)
    parts.append(pitch)
    return (np.concatenate(parts) / np.sqrt(len(parts))).astype(np.float32)


def cosine_distance(left: np.ndarray, right: np.ndarray) -> float:
    """Distance between two unit-length signatures (0 = identical, 2 = opposite)."""
    return float(1.0 - np.dot(left, right))


class SpeakerTracker:
    """Decides, window by window, whether the speaker has just changed."""

    def __init__(
        self,
        *,
        threshold: float = SPEAKER_CHANGE_DISTANCE,
        adaptation: float = CENTROID_ADAPTATION,
    ) -> None:
        self.threshold = threshold
        self.adaptation = adaptation
        self._centroid: np.ndarray | None = None

    def reset(self) -> None:
        """Forget the current speaker (a new session, or a pause in the audio)."""
        self._centroid = None

    @property
    def has_speaker(self) -> bool:
        return self._centroid is not None

    def update(self, samples: np.ndarray, sample_rate: int) -> bool:
        """Feed one transcribed window; return ``True`` when a new speaker starts.

        The first window never counts as a change: there is nothing to break the line
        from yet, and typing a newline first would leave a blank line.
        """
        signature = voice_signature(samples, sample_rate)
        if signature is None:
            return False
        centroid = self._centroid
        if centroid is None:
            self._centroid = signature
            return False
        distance = cosine_distance(signature, centroid)
        if distance >= self.threshold:
            self._centroid = signature
            return True
        blended = (1.0 - self.adaptation) * centroid + self.adaptation * signature
        norm = float(np.linalg.norm(blended))
        if norm > 1e-6:
            self._centroid = (blended / norm).astype(np.float32)
        return False
