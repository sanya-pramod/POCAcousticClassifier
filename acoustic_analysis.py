import numpy as np
import librosa
import logging
import unittest

logging.basicConfig(level=logging.INFO)

class  AcousticClassifier:
    """
    Rule-based acoustic classifier using FFT frequency band energy.
    Demonstrates algorithm rationale, structured logic, and modular design.
    """

    def __init__(self, thresholds):
        """
        thresholds: dict
        Example:
        {
            "Object_A": {"low": (0, 500), "high": (1000, 2000)},
            "Object_B": {"mid": (500, 1500)}
        }
        Randomm thresholds for POC, in practice these would be determined through analysis of training data.
        """
        self.thresholds = thresholds

    def load_audio(self, file_path):
        try:
            signal, sample_rate = librosa.load(file_path, sr=None)
            logging.info("Audio loaded successfully.")
            return signal, sample_rate
        except Exception as e:
            logging.error(f"Error loading audio file: {e}")
            raise

    def extract_frequency_spectrum(self, signal, sample_rate):
        fft = np.fft.fft(signal)
        magnitude = np.abs(fft)
        frequencies = np.fft.fftfreq(len(magnitude), 1/sample_rate)

        # Only positive frequencies
        positive_freqs = frequencies[:len(frequencies)//2]
        positive_magnitude = magnitude[:len(magnitude)//2]

        return positive_freqs, positive_magnitude


    def calculate_band_energy(self, freqs, magnitude, band_range):
        low, high = band_range
        band_mask = (freqs >= low) & (freqs <= high)
        return np.sum(magnitude[band_mask])


    def classify(self, freqs, magnitude):
        scores = {}

        for label, bands in self.thresholds.items():
            total_energy = 0
            for band_name, band_range in bands.items():
                energy = self.calculate_band_energy(freqs, magnitude, band_range)
                total_energy += energy
            scores[label] = total_energy

        # Select class with highest energy
        predicted_class = max(scores, key=scores.get)
        logging.info(f"Classification result: {predicted_class}")
        return predicted_class, scores


    def process_file(self, file_path):
        signal, sample_rate = self.load_audio(file_path)
        freqs, magnitude = self.extract_frequency_spectrum(signal, sample_rate)
        return self.classify(freqs, magnitude)
    
def analyse_classification_consistency(classifier, test_files):
    """
    Structured debugging function to evaluate classification stability.
    """
    results = {}

    for file in test_files:
        prediction, scores = classifier.process_file(file)
        results[file] = {
            "prediction": prediction,
            "scores": scores
        }

    return results


def detect_overlapping_thresholds(results):
    """
    Identifies ambiguous classifications where scores are too similar.
    Demonstrates structured analysis of algorithm limitations.
    """
    flagged = {}

    for file, data in results.items():
        scores = data["scores"]
        sorted_scores = sorted(scores.values(), reverse=True)

        if len(sorted_scores) > 1:
            if abs(sorted_scores[0] - sorted_scores[1]) < 1000:
                flagged[file] = "Potential overlap detected"

    return flagged

class TestAcousticClassifier(unittest.TestCase):

    def setUp(self):
        self.thresholds = {
            "Object_A": {"low": (0, 500)},
            "Object_B": {"mid": (500, 1500)}
        }
        self.classifier = AcousticClassifier(self.thresholds)

    def test_frequency_extraction(self):
        signal = np.random.randn(1024)
        sample_rate = 22050
        freqs, magnitude = self.classifier.extract_frequency_spectrum(signal, sample_rate)

        self.assertEqual(len(freqs), len(magnitude))
        self.assertTrue(len(freqs) > 0)

    def test_band_energy_calculation(self):
        freqs = np.linspace(0, 2000, 1000)
        magnitude = np.ones(1000)
        energy = self.classifier.calculate_band_energy(freqs, magnitude, (0, 500))
        self.assertTrue(energy > 0)

if __name__ == "__main__":
    unittest.main(verbosity=2)
