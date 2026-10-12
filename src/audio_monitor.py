import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd


class AudioMonitor:
    def __init__(self, sample_rate: int = 16000, chunk_duration: float = 1.0):
        self.sample_rate = sample_rate
        self.chunk_size = int(self.sample_rate * chunk_duration)
        self.buffer = np.zeros(self.chunk_size, dtype=np.float32)

        self.running = False
        self.is_crying = False
        self.current_rms = 0.0
        self.ambient_noise_floor = 0.005
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None

        # rolling burst history for cadence verification (stores timestamps of positive cries)
        self.burst_history: deque[float] = deque(maxlen=10)

        # acoustic infant cry bands
        self.cry_freq_low = 320.0
        self.cry_freq_high = 680.0
        self.cry_harmonic_high = 3400.0

    def start(self):
        if self.running:
            return self
        self.running = True
        self.thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.thread.start()
        return self

    def _listen_loop(self):
        try:
            with sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="float32"
            ) as stream:
                while self.running:
                    data, _ = stream.read(self.sample_rate // 4)
                    new_samples = data.flatten()

                    self.buffer = np.roll(self.buffer, -len(new_samples))
                    self.buffer[-len(new_samples) :] = new_samples

                    crying_detected, rms = self._analyze_audio(self.buffer)
                    with self.lock:
                        self.is_crying = crying_detected
                        self.current_rms = rms
        except Exception as e:
            print(f"[AUDIO ERROR] Microphone stream failed: {e}")
            self.running = False

    def _analyze_audio(self, audio: np.ndarray) -> tuple[bool, float]:
        now = time.time()
        rms = float(np.sqrt(np.mean(audio**2)))

        # update rolling ambient noise floor baseline via exponential moving average
        self.ambient_noise_floor = 0.95 * self.ambient_noise_floor + 0.05 * min(
            rms, 0.02
        )
        dynamic_threshold = max(0.010, self.ambient_noise_floor * 2.2)

        if rms < dynamic_threshold:
            return False, rms

        # fast fourier transform
        fft_vals = np.abs(np.fft.rfft(audio))
        freqs = np.fft.rfftfreq(len(audio), 1.0 / self.sample_rate)

        # compute power in fundamental infant vocal range vs harmonics
        fund_mask = (freqs >= self.cry_freq_low) & (freqs <= self.cry_freq_high)
        harm_mask = (freqs > self.cry_freq_high) & (freqs <= self.cry_harmonic_high)

        fund_energy = float(np.sum(fft_vals[fund_mask]))
        harm_energy = float(np.sum(fft_vals[harm_mask]))
        total_energy = float(np.sum(fft_vals)) + 1e-6

        cry_ratio = (fund_energy + harm_energy) / total_energy
        raw_cry_match = (cry_ratio > 0.38) and (fund_energy > (total_energy * 0.11))

        # cadence check: verify rhythmic bursts over time to reject single claps or speech
        if raw_cry_match:
            self.burst_history.append(now)

        # purge timestamps older than 3.5 seconds
        while self.burst_history and (now - self.burst_history[0]) > 3.5:
            self.burst_history.popleft()

        # positive infant cry requires at least 2 distinct acoustic bursts within 3.5s
        verified_cadence = len(self.burst_history) >= 2
        return verified_cadence, rms

    def get_status(self) -> tuple[bool, float]:
        with self.lock:
            return self.is_crying, self.current_rms

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
