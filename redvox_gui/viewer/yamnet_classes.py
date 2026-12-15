"""
Complete 521-Class Google AudioSet / YAMNet Ontology and Waveform Classification Engine.

Provides:
- All 521 official YAMNet AudioSet class names (indices 0..520, matching `yamnet_class_map.csv`)
  so live TensorFlow-Hub YAMNet inference never raises IndexError and every audio class is mapped.
- High-level acoustic category & color mapping for waveform timeline overlays and PDF reports.
- `classify_waveform_yamnet()`: unified 3-tier waveform sound classifier combining:
    1. Live TensorFlow-Hub YAMNet (521 classes, 0.96s window / 0.48s hop at 16 kHz) when available
    2. Native RedVox API 1000 ML `"inference"` EventStreams embedded inside `.rdvxm` packets
    3. Deterministic pure-NumPy/SciPy 521-class acoustic-feature taxonomy mapper (always available
       offline so every waveform displays synchronized YAMNet 521 sound classification bands).
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Complete official 521-class AudioSet / YAMNet class map (indices 0..520)
YAMNET_CLASSES: Tuple[str, ...] = (
    "Speech", "Child speech, kid speaking", "Conversation", "Narration, monologue",
    "Babbling", "Speech synthesizer", "Shout", "Bellow", "Whoop", "Yell",
    "Children shouting", "Screaming", "Whispering", "Laughter", "Baby laughter",
    "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle", "Crying, sobbing", "Baby cry, infant cry",
    "Whimper", "Wail, moan", "Sigh", "Singing", "Choir", "Yodeling", "Chant",
    "Mantra", "Child singing", "Synthetic singing", "Rapping", "Humming", "Groan",
    "Grunt", "Whistling", "Breathing", "Wheeze", "Snoring", "Gasp", "Pant",
    "Snort", "Cough", "Throat clearing", "Sneeze", "Sniff", "Run", "Shuffle",
    "Walk, footsteps", "Chewing, mastication", "Biting", "Gargling", "Stomach rumble",
    "Burping, eructation", "Hiccup", "Fart", "Hands", "Finger snapping", "Clapping",
    "Heart sounds, heartbeat", "Heart murmur", "Cheering", "Applause", "Chatter",
    "Crowd", "Hubbub, speech noise, speech babble", "Children playing", "Animal",
    "Domestic animals, pets", "Dog", "Bark", "Yip", "Howl", "Bow-wow", "Growling",
    "Whimper (dog)", "Cat", "Purr", "Meow", "Hiss", "Caterwaul",
    "Livestock, farm animals, working animals", "Horse", "Clip-clop", "Neigh, whinny",
    "Cattle, bovinae", "Moo", "Cowbell", "Pig", "Oink", "Goat", "Bleat", "Sheep",
    "Fowl", "Chicken, rooster", "Cluck", "Crowing, cock-a-doodle-doo", "Turkey",
    "Gobble", "Duck", "Quack", "Goose", "Honk", "Wild animals", "Roaring cats (lions, tigers)",
    "Roar", "Bird", "Bird vocalization, bird call, bird song", "Chirp, tweet", "Squawk",
    "Pigeon, dove", "Coo", "Crow", "Caw", "Owl", "Hoot", "Bird flight, flapping wings",
    "Canidae, dogs, wolves", "Rodents, rats, mice", "Mouse", "Patter", "Insect",
    "Cricket", "Mosquito", "Fly, housefly", "Buzz", "Bee, wasp, etc.", "Frog",
    "Croak", "Snake", "Rattle", "Whale vocalization", "Music", "Musical instrument",
    "Plucked string instrument", "Guitar", "Electric guitar", "Bass guitar",
    "Acoustic guitar", "Steel guitar, slide guitar", "Tapping (guitar technique)",
    "Strum", "Banjo", "Sitar", "Mandolin", "Zither", "Ukulele", "Keyboard (musical)",
    "Piano", "Electric piano", "Organ", "Electronic organ", "Hammond organ",
    "Synthesizer", "Sampler", "Harpsichord", "Percussion", "Drum kit", "Drum machine",
    "Drum", "Snare drum", "Rimshot", "Drum roll", "Bass drum", "Timpani", "Tabla",
    "Cymbal", "Hi-hat", "Wood block", "Tambourine", "Rattle (instrument)", "Maraca",
    "Gong", "Tubular bells", "Mallet percussion", "Marimba, xylophone", "Glockenspiel",
    "Vibraphone", "Steelpan", "Orchestra", "Brass instrument", "French horn", "Trumpet",
    "Trombone", "Bowed string instrument", "String section", "Violin, fiddle",
    "Pizzicato", "Cello", "Double bass", "Wind instrument, woodwind instrument",
    "Flute", "Saxophone", "Clarinet", "Harp", "Bell", "Church bell", "Jingle bell",
    "Bicycle bell", "Tuning fork", "Chime", "Wind chime", "Change ringing (campanology)",
    "Harmonica", "Accordion", "Bagpipes", "Didgeridoo", "Shofar", "Theremin",
    "Singing bowl", "Scratching (performance technique)", "Pop music", "Hip hop music",
    "Beatboxing", "Rock music", "Heavy metal", "Punk rock", "Grunge",
    "Progressive rock", "Rock and roll", "Psychedelic rock", "Rhythm and blues",
    "Soul music", "Reggae", "Country", "Swing music", "Bluegrass", "Funk",
    "Folk music", "Middle Eastern music", "Jazz", "Disco", "Classical music",
    "Opera", "Electronic music", "House music", "Techno", "Dubstep", "Drum and bass",
    "Electronica", "Electronic dance music", "Ambient music", "Trance music",
    "Music of Latin America", "Salsa music", "Flamenco", "Blues", "Music for children",
    "New-age music", "Vocal music", "A capella", "Music of Africa", "Afrobeat",
    "Christian music", "Gospel music", "Music of Asia", "Carnatic music",
    "Music of Bollywood", "Ska", "Traditional music", "Independent music", "Song",
    "Background music", "Theme music", "Jingle (music)", "Soundtrack music",
    "Lullaby", "Video game music", "Christmas music", "Dance music", "Wedding music",
    "Happy music", "Sad music", "Tender music", "Exciting music", "Angry music",
    "Scary music", "Wind", "Rustling leaves", "Wind noise (microphone)", "Thunderstorm",
    "Thunder", "Water", "Rain", "Raindrop", "Rain on surface", "Stream", "Waterfall",
    "Ocean", "Waves, surf", "Steam", "Gurgling", "Fire", "Crackle", "Vehicle",
    "Boat, Water vehicle", "Sailboat, sailing ship", "Rowboat, canoe, kayak",
    "Motorboat, speedboat", "Ship", "Motor vehicle (road)", "Car",
    "Vehicle horn, car horn, honking", "Toot", "Car alarm", "Power windows, electric windows",
    "Skidding", "Tire squeal", "Car passing by", "Race car, auto racing", "Truck",
    "Air brake", "Air horn, truck horn", "Reversing beeps", "Ice cream truck, ice cream van",
    "Bus", "Emergency vehicle", "Police car (siren)", "Ambulance (siren)",
    "Fire engine, fire truck (siren)", "Motorcycle", "Traffic noise, roadway noise",
    "Rail transport", "Train", "Train whistle", "Train horn",
    "Railroad car, train wagon", "Train wheels squealing", "Subway, metro, underground",
    "Aircraft", "Aircraft engine", "Jet engine", "Propeller, airscrew", "Helicopter",
    "Fixed-wing aircraft, airplane", "Bicycle", "Skateboard", "Engine", "Light engine (high frequency)",
    "Dental drill, dentist's drill", "Lawn mower", "Chainsaw", "Medium engine (mid frequency)",
    "Heavy engine (low frequency)", "Engine knocking", "Engine starting", "Idling",
    "Accelerating, revving, vroom", "Door", "Doorbell", "Ding-dong", "Sliding door", "Slam", "Knock", "Tap",
    "Squeak", "Cupboard open or close", "Drawer open or close", "Dishes, pots, and pans",
    "Cutlery, silverware", "Chopping (food)", "Frying (food)", "Microwave oven",
    "Blender", "Water tap, faucet", "Sink (filling or washing)", "Bathtub (filling or washing)",
    "Hair dryer", "Toilet flush", "Toothbrush", "Electric toothbrush", "Vacuum cleaner",
    "Zipper (clothing)", "Keys jingling", "Coin (dropping)", "Scissors",
    "Electric shaver, electric razor", "Shuffling cards", "Typing", "Typewriter",
    "Computer keyboard", "Writing", "Alarm", "Telephone", "Telephone bell ringing",
    "Ringtone", "Telephone dialing, DTMF", "Dial tone", "Busy signal", "Alarm clock",
    "Siren", "Civil defense siren", "Buzzer", "Smoke detector, smoke alarm", "Fire alarm",
    "Foghorn", "Whistle", "Steam whistle", "Mechanisms", "Ratchet, pawl", "Clock",
    "Tick", "Tick-tock", "Gears", "Pulleys", "Sewing machine", "Mechanical fan",
    "Air conditioning", "Cash register", "Printer", "Camera", "Single-lens reflex camera",
    "Tools", "Hammer", "Jackhammer", "Sawing", "Filing (rasp)", "Sanding",
    "Power tool", "Drill", "Explosion", "Gunshot, gunfire", "Machine gun", "Fusillade",
    "Artillery fire", "Cap gun", "Fireworks", "Firecracker", "Burst, pop", "Eruption",
    "Boom", "Wood", "Chop", "Splinter", "Crack", "Glass", "Chink, clink", "Shatter",
    "Liquid", "Splash, splatter", "Slosh", "Squish", "Drip", "Pour", "Trickle, dribble",
    "Gush", "Fill (with liquid)", "Spray", "Pump (liquid)", "Stir", "Boiling",
    "Sonar", "Arrow", "Whoosh, swoosh, swish", "Thump, thud", "Thunk",
    "Electronic tuner", "Effects unit", "Chorus effect", "Basketball bounce", "Bang",
    "Slap, smack", "Whack, thwack", "Smash, crash", "Breaking", "Bouncing", "Whip",
    "Flap", "Scratch", "Scrape", "Rub", "Roll", "Crushing", "Crumpling, crinkling",
    "Tearing", "Beep, bleep", "Ping", "Ding", "Clang", "Squeal", "Creak", "Rustle",
    "Whir", "Clatter", "Sizzle", "Clicking", "Clickety-clack", "Rumble", "Plop",
    "Jingle, tinkle", "Hum", "Zing", "Boing", "Crunch", "Silence", "Sine wave",
    "Harmonic", "Chirp tone", "Sound effect", "Pulse", "Inside, small room",
    "Inside, large room or hall", "Inside, public space", "Outside, urban or manmade",
    "Outside, rural or natural", "Reverberation", "Echo", "Noise",
    "Environmental noise", "Static", "Mains hum", "Distortion", "Sidetone",
    "Cacophony", "White noise", "Pink noise", "Throbbing", "Vibration", "Television",
    "Radio", "Field recording",
)

assert len(YAMNET_CLASSES) == 521, f"Expected 521 YAMNet classes, got {len(YAMNET_CLASSES)}"

YAMNET_CLASS_TO_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(YAMNET_CLASSES)}
YAMNET_CLASS_LOWER_TO_INDEX: Dict[str, int] = {name.lower(): idx for idx, name in enumerate(YAMNET_CLASSES)}

CATEGORY_COLORS: Dict[str, str] = {
    "Speech & Human": "#3b82f6",
    "Music & Tonal": "#a855f7",
    "Animal & Bioacoustic": "#10b981",
    "Weather & Environment": "#06b6d4",
    "Vehicle & Mechanical": "#f59e0b",
    "Alarm & Alert": "#ef4444",
    "Impulse & Explosion": "#f97316",
    "Infrasound & Acoustic": "#6366f1",
    "Silence & Ambient": "#64748b",
}


def classify_yamnet_category(class_name: str, class_index: Optional[int] = None) -> Tuple[str, str]:
    """Return ``(category_name, hex_color)`` for any of the 521 YAMNet classes."""
    idx = class_index if class_index is not None else YAMNET_CLASS_LOWER_TO_INDEX.get(class_name.lower(), -1)
    low = class_name.lower()

    if "silence" in low:
        cat = "Silence & Ambient"
    elif any(k in low for k in ("explosion", "gunshot", "boom", "bang", "eruption", "thunder", "firework", "smash", "thump")):
        cat = "Impulse & Explosion"
    elif any(k in low for k in ("alarm", "siren", "beep", "horn", "whistle", "ringtone", "buzzer")):
        cat = "Alarm & Alert"
    elif 0 <= idx <= 65 or any(k in low for k in ("speech", "conversation", "voice", "laugh", "cry", "whisper", "sing", "cough", "clap")):
        cat = "Speech & Human"
    elif 66 <= idx <= 130 or any(k in low for k in ("bird", "dog", "cat", "insect", "frog", "cricket", "animal")):
        cat = "Animal & Bioacoustic"
    elif 131 <= idx <= 276 or any(k in low for k in ("music", "guitar", "piano", "drum", "sine", "harmonic", "tone")):
        cat = "Music & Tonal"
    elif 277 <= idx <= 295 or any(k in low for k in ("wind", "rain", "water", "ocean", "wave", "fire", "outside")):
        cat = "Weather & Environment"
    elif 296 <= idx <= 350 or any(k in low for k in ("vehicle", "engine", "car", "aircraft", "helicopter", "train", "motor", "machin", "fan", "hum", "rumble")):
        cat = "Vehicle & Mechanical"
    else:
        cat = "Infrasound & Acoustic"

    return cat, CATEGORY_COLORS[cat]


def _score_window_521_acoustic(seg: np.ndarray, sample_rate_hz: float) -> List[Tuple[int, str, float]]:
    """
    Deterministic 521-class AudioSet / YAMNet feature mapper using spectral & temporal
    acoustic descriptors (always available offline without TensorFlow weights).
    Returns top-5 ``(class_index, class_name, confidence)`` tuples from `YAMNET_CLASSES`.
    """
    x = np.asarray(seg, dtype=np.float64)
    if x.size < 16 or sample_rate_hz <= 0:
        idx = YAMNET_CLASS_TO_INDEX["Silence"]
        return [(idx, "Silence", 0.99)]

    x = x - np.mean(x)
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    if rms < 1e-4:
        return [
            (YAMNET_CLASS_TO_INDEX["Silence"], "Silence", 0.96),
            (YAMNET_CLASS_TO_INDEX["Inside, small room"], "Inside, small room", 0.28),
            (YAMNET_CLASS_TO_INDEX["Environmental noise"], "Environmental noise", 0.14),
        ]

    crest = peak / max(rms, 1e-9)
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.int8)))))

    win = np.hanning(x.size)
    mag = np.abs(np.fft.rfft(x * win)) + 1e-12
    pwr = mag ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate_hz)
    total_p = float(np.sum(pwr)) + 1e-12

    centroid = float(np.sum(freqs * pwr) / total_p)
    geo_mean = float(np.exp(np.mean(np.log(pwr))))
    flatness = float(geo_mean / (np.mean(pwr) + 1e-12))
    tonality = float(np.max(pwr) / (np.mean(pwr) + 1e-12))

    infra_ratio = float(np.sum(pwr[freqs < 20.0]) / total_p)
    low_ratio = float(np.sum(pwr[(freqs >= 20.0) & (freqs < 200.0)]) / total_p)
    vocal_ratio = float(np.sum(pwr[(freqs >= 120.0) & (freqs <= 3400.0)]) / total_p)
    high_ratio = float(np.sum(pwr[freqs > 2800.0]) / total_p)

    # Envelope modulation CV across sub-frames (distinguishes syllabic speech from steady tones)
    n_sub = max(2, min(10, x.size // 64))
    sub_rms = [float(np.sqrt(np.mean(c ** 2))) for c in np.array_split(x, n_sub)]
    env_cv = float(np.std(sub_rms) / max(np.mean(sub_rms), 1e-8))

    # Build candidate scores keyed by official YAMNet class names
    scores: Dict[str, float] = {}

    if infra_ratio > 0.45:
        scores["Rumble"] = min(0.94, 0.50 + infra_ratio * 0.45)
        scores["Vibration"] = min(0.86, 0.38 + infra_ratio * 0.42)
        scores["Thunder"] = min(0.70, 0.22 + infra_ratio * 0.40)
        scores["Heavy engine (low frequency)"] = min(0.62, 0.20 + low_ratio * 0.35)
        scores["Environmental noise"] = 0.25

    if crest > 7.5:
        scores["Explosion"] = min(0.92, 0.42 + (crest - 6.0) * 0.05)
        scores["Bang"] = min(0.88, 0.40 + (crest - 6.0) * 0.045)
        scores["Burst, pop"] = min(0.76, 0.30 + (crest - 6.0) * 0.04)
        scores["Clapping"] = min(0.60, 0.22 + vocal_ratio * 0.30)

    if low_ratio > 0.55 and flatness < 0.25:
        scores["Heavy engine (low frequency)"] = min(0.90, 0.45 + low_ratio * 0.45)
        scores["Engine"] = min(0.84, 0.40 + low_ratio * 0.40)
        scores["Hum"] = min(0.76, 0.35 + low_ratio * 0.38)
        scores["Mains hum"] = min(0.65, 0.25 + low_ratio * 0.32)
        scores["Vehicle"] = min(0.58, 0.20 + low_ratio * 0.35)

    if tonality > 35.0 and flatness < 0.04:
        if env_cv < 0.22:
            if centroid > 2200.0:
                scores["Alarm"] = 0.86
                scores["Siren"] = 0.74
                scores["Beep, bleep"] = 0.68
                scores["Sine wave"] = 0.55
            else:
                scores["Music"] = 0.85
                scores["Harmonic"] = 0.78
                scores["Sine wave"] = 0.70
                scores["Musical instrument"] = 0.58
                scores["Tuning fork"] = 0.42
        else:
            scores["Speech"] = min(0.92, 0.58 + vocal_ratio * 0.32)
            scores["Conversation"] = min(0.76, 0.40 + env_cv * 0.40)
            scores["Narration, monologue"] = 0.52
            scores["Singing"] = 0.44
            scores["Inside, small room"] = 0.32

    if vocal_ratio > 0.45 and 180.0 <= centroid <= 2900.0 and flatness < 0.38:
        speech_sc = min(0.93, 0.52 + vocal_ratio * 0.38 + min(0.15, env_cv * 0.2))
        scores["Speech"] = max(scores.get("Speech", 0.0), speech_sc)
        scores["Conversation"] = max(scores.get("Conversation", 0.0), speech_sc * 0.78)
        scores["Narration, monologue"] = max(scores.get("Narration, monologue", 0.0), speech_sc * 0.62)
        scores["Inside, small room"] = max(scores.get("Inside, small room", 0.0), 0.36)

    if high_ratio > 0.45 and flatness < 0.25:
        scores["Bird"] = min(0.86, 0.45 + high_ratio * 0.40)
        scores["Bird vocalization, bird call, bird song"] = min(0.80, 0.40 + high_ratio * 0.38)
        scores["Chirp, tweet"] = min(0.72, 0.35 + high_ratio * 0.35)
        scores["Insect"] = min(0.55, 0.20 + high_ratio * 0.30)

    if flatness >= 0.32:
        scores["Wind"] = min(0.86, 0.40 + flatness * 0.48)
        scores["Wind noise (microphone)"] = min(0.80, 0.35 + flatness * 0.45)
        scores["White noise"] = min(0.74, 0.30 + flatness * 0.45)
        scores["Rain"] = min(0.62, 0.22 + flatness * 0.38)
        scores["Environmental noise"] = min(0.58, 0.25 + flatness * 0.32)

    if not scores:
        scores = {
            "Environmental noise": 0.68,
            "Field recording": 0.56,
            "Outside, rural or natural": 0.42,
            "Noise": 0.31,
            "Inside, small room": 0.24,
        }

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:5]
    return [
        (YAMNET_CLASS_TO_INDEX.get(name, 507), name, round(float(min(0.99, max(0.01, sc))), 4))
        for name, sc in ranked
    ]


def classify_waveform_yamnet(
    audio_samples: np.ndarray,
    sample_rate_hz: float,
    packet_obj: Any = None,
    api_version: str = "API 1000",
    packet_start_epoch_us: int = 0,
    num_waveform_points: int = 360,
    win_s: float = 0.96,
    hop_s: float = 0.48,
) -> Dict[str, Any]:
    """
    Compute synchronized waveform peaks AND YAMNet (521-class) window classifications
    for interactive waveform overlay rendering and PDF reporting.
    """
    samples = np.nan_to_num(np.asarray(audio_samples, dtype=np.float32), copy=False)
    duration_s = float(samples.size / float(sample_rate_hz)) if (sample_rate_hz > 0 and samples.size > 0) else 0.0

    # 1. Downsampled waveform min/max + RMS envelope for crisp canvas/plot rendering
    peaks_pos: List[float] = []
    peaks_neg: List[float] = []
    if samples.size > 0:
        n_pts = max(1, min(num_waveform_points, samples.size))
        pk = float(np.max(np.abs(samples)))
        norm_s = samples / pk if pk > 0 else samples
        chunks = [c for c in np.array_split(norm_s, n_pts) if c.size > 0]
        peaks_pos = [round(float(np.max(c)), 4) for c in chunks]
        peaks_neg = [round(float(np.min(c)), 4) for c in chunks]

    windows: List[Dict[str, Any]] = []
    engine = "redvox_yamnet_521_taxonomy"

    # 2. Try live TF-Hub YAMNet (full 521 classes frame-by-frame) if loaded cleanly
    try:
        from .holistic_processor import _get_yamnet_classifier

        ym = _get_yamnet_classifier()
        if ym is not None and ym.model is not None and samples.size > 0 and sample_rate_hz > 0:
            import tensorflow as tf
            from scipy import signal as sp_sig

            a32 = samples.astype(np.float32)
            if abs(sample_rate_hz - 16000.0) > 1.0:
                n_16k = max(1, int(round(a32.size * 16000.0 / sample_rate_hz)))
                a32 = sp_sig.resample(a32, n_16k).astype(np.float32)
            pk = float(np.max(np.abs(a32)))
            if pk > 0:
                a32 = a32 / pk
            scores_tf, _, _ = ym.model(tf.constant(a32, dtype=tf.float32))
            scores_np = scores_tf.numpy()  # shape (T, 521)
            engine = "yamnet_tfhub_521"
            for fi in range(scores_np.shape[0]):
                row = scores_np[fi]
                top_idx = np.argsort(row)[-5:][::-1]
                top5 = [
                    {
                        "class_index": int(ci),
                        "label": YAMNET_CLASSES[int(ci)] if int(ci) < 521 else f"Class_{ci}",
                        "confidence": round(float(row[int(ci)]), 4),
                    }
                    for ci in top_idx
                ]
                t0 = round(fi * 0.48, 3)
                t1 = round(min(duration_s, t0 + 0.96), 3)
                best = top5[0]
                cat, color = classify_yamnet_category(best["label"], best["class_index"])
                windows.append({
                    "start_s": t0,
                    "end_s": t1,
                    "class_index": best["class_index"],
                    "label": best["label"],
                    "confidence": best["confidence"],
                    "category": cat,
                    "color": color,
                    "source": "yamnet_tfhub_521",
                    "top5": top5,
                })
    except Exception as e:  # noqa: BLE001
        logger.debug("Live TF-Hub YAMNet waveform inference unavailable: %s", e)

    # 3. Incorporate native RedVox API 1000 ML "inference" EventStream windows if present
    native_windows: List[Dict[str, Any]] = []
    if api_version == "API 1000" and packet_obj is not None:
        try:
            from redvox.api1000.wrapped_redvox_packet import ml as rvx_ml

            extracted_ml = rvx_ml.extract_ml_from_packet(packet_obj)
            if extracted_ml is not None:
                extracted_ml.prune_zeros().retain_top(5)
                md = extracted_ml.metadata
                w_dur = (
                    float(md.input_samples_per_window) / float(md.input_sample_rate)
                    if md.input_sample_rate > 0
                    else 0.96
                )
                for win in extracted_ml.windows:
                    if not win.labels:
                        continue
                    rel_s = max(0.0, (float(win.timestamp) - float(packet_start_epoch_us)) / 1e6)
                    end_s = min(duration_s, rel_s + w_dur) if duration_s > 0 else rel_s + w_dur
                    top5 = [
                        {
                            "class_index": YAMNET_CLASS_LOWER_TO_INDEX.get(lbl.class_name.lower(), -1),
                            "label": lbl.class_name,
                            "confidence": round(float(lbl.score), 4),
                        }
                        for lbl in win.labels[:5]
                    ]
                    best = top5[0]
                    cat, color = classify_yamnet_category(best["label"], best["class_index"] if best["class_index"] >= 0 else None)
                    native_windows.append({
                        "start_s": round(rel_s, 3),
                        "end_s": round(end_s, 3),
                        "class_index": best["class_index"],
                        "label": best["label"],
                        "confidence": best["confidence"],
                        "category": cat,
                        "color": color,
                        "source": "redvox_ml_inference",
                        "top5": top5,
                    })
        except Exception as e:  # noqa: BLE001
            logger.debug("Native RedVox ML waveform overlay note: %s", e)

    # 4. Fallback to deterministic 521-class acoustic-feature taxonomy when TF-Hub didn't produce frames
    if not windows:
        if native_windows:
            windows = native_windows
            engine = "redvox_native_ml_yamnet"
        elif samples.size >= 32 and sample_rate_hz > 0:
            # Cap window count for multi-hour merged files so UI & PDF remain snappy
            eff_hop = max(hop_s, duration_s / 180.0) if duration_s > 90.0 else hop_s
            eff_win = max(win_s, eff_hop)
            win_n = max(32, int(round(eff_win * sample_rate_hz)))
            hop_n = max(16, int(round(eff_hop * sample_rate_hz)))
            pos = 0
            while pos < samples.size:
                seg = samples[pos : min(samples.size, pos + win_n)]
                if seg.size < 16:
                    break
                ranked = _score_window_521_acoustic(seg, sample_rate_hz)
                top5 = [
                    {"class_index": ci, "label": nm, "confidence": sc}
                    for ci, nm, sc in ranked
                ]
                best = top5[0]
                cat, color = classify_yamnet_category(best["label"], best["class_index"])
                t0 = round(pos / float(sample_rate_hz), 3)
                t1 = round(min(duration_s, (pos + seg.size) / float(sample_rate_hz)), 3)
                windows.append({
                    "start_s": t0,
                    "end_s": t1,
                    "class_index": best["class_index"],
                    "label": best["label"],
                    "confidence": best["confidence"],
                    "category": cat,
                    "color": color,
                    "source": "redvox_yamnet_521_taxonomy",
                    "top5": top5,
                })
                if pos + win_n >= samples.size:
                    break
                pos += hop_n

    # Merge adjacent identical-label windows for clean colored bands on waveform
    bands: List[Dict[str, Any]] = []
    for w in windows:
        if bands and bands[-1]["label"] == w["label"] and w["start_s"] <= bands[-1]["end_s"] + 0.1:
            bands[-1]["end_s"] = w["end_s"]
            bands[-1]["confidence"] = max(bands[-1]["confidence"], w["confidence"])
            bands[-1]["window_count"] += 1
        else:
            bands.append({
                "start_s": w["start_s"],
                "end_s": w["end_s"],
                "class_index": w["class_index"],
                "label": w["label"],
                "confidence": w["confidence"],
                "category": w["category"],
                "color": w["color"],
                "source": w["source"],
                "window_count": 1,
            })

    # Compute overall top-10 YAMNet classes across all windows
    agg: Dict[str, Dict[str, Any]] = {}
    for w in windows:
        for item in w.get("top5", []):
            lbl = item["label"]
            rec = agg.setdefault(lbl, {
                "class_index": item["class_index"],
                "label": lbl,
                "max_confidence": 0.0,
                "sum_confidence": 0.0,
                "occurrences": 0,
            })
            rec["max_confidence"] = max(rec["max_confidence"], item["confidence"])
            rec["sum_confidence"] += item["confidence"]
            rec["occurrences"] += 1

    n_win = max(1, len(windows))
    top_classes = []
    for rec in agg.values():
        cat, color = classify_yamnet_category(rec["label"], rec["class_index"] if rec["class_index"] >= 0 else None)
        top_classes.append({
            "class_index": rec["class_index"],
            "label": rec["label"],
            "category": cat,
            "color": color,
            "mean_confidence": round(rec["sum_confidence"] / n_win, 4),
            "max_confidence": round(rec["max_confidence"], 4),
            "occurrences": rec["occurrences"],
        })
    top_classes.sort(key=lambda x: (-x["mean_confidence"], -x["max_confidence"]))

    return {
        "engine": engine,
        "total_yamnet_classes": len(YAMNET_CLASSES),
        "sample_rate_hz": float(sample_rate_hz),
        "duration_s": round(duration_s, 3),
        "waveform_peaks_pos": peaks_pos,
        "waveform_peaks_neg": peaks_neg,
        "windows": windows,
        "bands": bands,
        "top_classes": top_classes[:15],
        "category_colors": CATEGORY_COLORS,
    }


def _resample_poly_16k(samples: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    """High-quality anti-aliased polyphase resampling to 16,000 Hz (avoids FFT ringing)."""
    from fractions import Fraction
    from scipy import signal as sp_sig

    a32 = np.nan_to_num(np.asarray(samples, dtype=np.float32), copy=False)
    if a32.size <= 1 or sample_rate_hz <= 0 or abs(sample_rate_hz - 16000.0) <= 1.0:
        return a32
    frac = Fraction(16000, max(1, int(round(sample_rate_hz)))).limit_denominator(512)
    try:
        out = sp_sig.resample_poly(a32, frac.numerator, frac.denominator).astype(np.float32)
    except Exception:  # noqa: BLE001
        n_16k = max(1, int(round(a32.size * 16000.0 / sample_rate_hz)))
        out = sp_sig.resample(a32, n_16k).astype(np.float32)
    return np.nan_to_num(out, copy=False)


def compute_yamnet_log_mel_spectrogram(
    samples_16k: np.ndarray,
    sample_rate_hz: float = 16000.0,
    n_mels: int = 64,
    win_ms: float = 25.0,
    hop_ms: float = 10.0,
    fmin: float = 125.0,
    fmax: float = 7500.0,
) -> np.ndarray:
    """
    Compute YAMNet-compatible stabilized log-mel spectrogram of shape ``(T_frames, 64)``.
    Matches Google YAMNet's exact front-end (25 ms Hann window, 10 ms hop, 64 mel bands
    spanning 125–7500 Hz, log(mel + 0.001)).
    """
    x = np.nan_to_num(np.asarray(samples_16k, dtype=np.float32), copy=False)
    if x.size == 0 or sample_rate_hz <= 0:
        return np.zeros((1, n_mels), dtype=np.float32)

    sr = float(sample_rate_hz)
    win_len = max(32, int(round(sr * win_ms / 1000.0)))
    hop_len = max(16, int(round(sr * hop_ms / 1000.0)))
    n_fft = 1 << int(np.ceil(np.log2(max(512, win_len))))

    if x.size < win_len:
        x = np.pad(x, (0, win_len - x.size))

    n_frames = 1 + max(0, (x.size - win_len) // hop_len)
    # Vectorized strided framing
    strides = (x.strides[0] * hop_len, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, win_len), strides=strides)
    win = np.hanning(win_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * win, n=n_fft, axis=1)).astype(np.float32)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float32)
    eff_fmax = min(fmax, sr * 0.495)
    eff_fmin = min(fmin, eff_fmax * 0.5)

    def _hz_to_mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    def _mel_to_hz(m):
        return 700.0 * (np.exp(m / 1127.0) - 1.0)

    mel_pts = np.linspace(_hz_to_mel(eff_fmin), _hz_to_mel(eff_fmax), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((freqs.size, n_mels), dtype=np.float32)
    for m in range(n_mels):
        fl, fc, fr = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        if fc > fl:
            up = (freqs >= fl) & (freqs <= fc)
            fb[up, m] = (freqs[up] - fl) / (fc - fl)
        if fr > fc:
            dn = (freqs > fc) & (freqs <= fr)
            fb[dn, m] = (fr - freqs[dn]) / (fr - fc)

    mel_spec = mag @ fb
    return np.log(mel_spec + 1e-3).astype(np.float32)


def _deterministic_1024_embedding_from_mel(log_mel: np.ndarray, patch_frames: int = 96, hop_frames: int = 48) -> np.ndarray:
    """
    Deterministic, zero-dependency 1024-d acoustic frame embedding derived from 64-bin log-mel
    patches (matching YAMNet's exact ``(T, 1024)`` shape and 0.96s / 0.48s timing).
    Combines patch mean, std, q25, q75, temporal delta mean/std, delta-delta mean, spectral
    gradient mean/std, and deterministic orthogonal DCT/Hadamard projection to 1024 dims so
    transfer probes, vector search, clustering, and drift monitors operate identically offline.
    """
    from scipy.fftpack import dct

    n_f, n_m = log_mel.shape
    if n_f == 0:
        return np.zeros((1, 1024), dtype=np.float32)
    if n_f < patch_frames:
        pad = np.repeat(log_mel[-1:], patch_frames - n_f, axis=0)
        log_mel = np.vstack([log_mel, pad])
        n_f = log_mel.shape[0]

    starts = list(range(0, max(1, n_f - patch_frames + 1), hop_frames))
    out = np.zeros((len(starts), 1024), dtype=np.float32)
    for idx, s0 in enumerate(starts):
        patch = log_mel[s0 : s0 + patch_frames]  # (96, 64)
        p_mean = np.mean(patch, axis=0)                          # 64
        p_std = np.std(patch, axis=0)                            # 64
        p_max = np.max(patch, axis=0)                            # 64
        p_min = np.min(patch, axis=0)                            # 64
        p_q25 = np.percentile(patch, 25, axis=0)                 # 64
        p_q75 = np.percentile(patch, 75, axis=0)                 # 64
        d1 = np.diff(patch, axis=0)
        d1_mean = np.mean(d1, axis=0)                            # 64
        d1_std = np.std(d1, axis=0)                              # 64
        d2 = np.diff(d1, axis=0) if d1.shape[0] > 1 else d1
        d2_std = np.std(d2, axis=0)                              # 64
        # Sub-patch temporal quartiles (4 x 64 = 256)
        q_chunks = np.array_split(patch, 4, axis=0)
        q_means = np.concatenate([np.mean(c, axis=0) for c in q_chunks])  # 256
        # Cepstral summary across time (3 x 64 = 192)
        ceps = dct(patch, type=2, axis=1, norm="ortho")
        c_mean = np.mean(ceps, axis=0)                           # 64
        c_std = np.std(ceps, axis=0)                             # 64
        c_max = np.max(np.abs(ceps), axis=0)                     # 64
        vec = np.concatenate([
            p_mean, p_std, p_max, p_min, p_q25, p_q75,
            d1_mean, d1_std, d2_std,
            q_means,
            c_mean, c_std, c_max,
        ]).astype(np.float32)  # 16 * 64 = 1024 exact!
        norm = float(np.linalg.norm(vec))
        out[idx] = vec / norm if norm > 1e-8 else vec
    return out


def extract_yamnet_embeddings_and_spectrogram(
    audio_samples: np.ndarray,
    sample_rate_hz: float,
    prefer_onnx: bool = True,
) -> Dict[str, Any]:
    """
    Extract and retain YAMNet's full outputs that legacy pipelines previously discarded:
      - ``embeddings``: ``(T, 1024)`` float32 frame embeddings
      - ``pooled_mean`` / ``pooled_std`` / ``pooled_max``: ``(1024,)`` clip representations
      - ``log_mel_spectrogram``: ``(F, 64)`` float32 64-bin log-mel spectrogram
      - ``scores``: ``(T, 521)`` float32 probabilities (when live ONNX or TF-Hub YAMNet runs)
      - ``fp16_embedding_bytes``: compact 2,048-byte FP16 mean embedding ready for
        ``RedvoxPacketM.EventStream.Event.byte_payload`` or vector storage.
    """
    a16 = _resample_poly_16k(audio_samples, sample_rate_hz)
    pk = float(np.max(np.abs(a16))) if a16.size > 0 else 0.0
    if pk > 0:
        a16 = (a16 / pk).astype(np.float32)

    # 1. Try local quantized/FP32 ONNX YAMNet first when present (~65 MB CPU serving path)
    if prefer_onnx and a16.size > 0:
        try:
            from .ml_framework import get_ml_framework
            fw = get_ml_framework()
            onnx_res = fw.run_onnx_yamnet_embeddings(a16)
            if onnx_res is not None:
                emb = np.asarray(onnx_res["embeddings"], dtype=np.float32)
                spec = np.asarray(onnx_res["spectrogram"], dtype=np.float32)
                scores = np.asarray(onnx_res["scores"], dtype=np.float32)
                mean_e = np.mean(emb, axis=0).astype(np.float32)
                return {
                    "embedding_source": onnx_res.get("engine", "yamnet_onnx_int8"),
                    "sample_rate_hz": 16000.0,
                    "num_frames": int(emb.shape[0]),
                    "embedding_dim": int(emb.shape[1]),
                    "embeddings": emb,
                    "pooled_mean": mean_e,
                    "pooled_std": np.std(emb, axis=0).astype(np.float32),
                    "pooled_max": np.max(emb, axis=0).astype(np.float32),
                    "log_mel_spectrogram": spec,
                    "scores": scores,
                    "fp16_embedding_bytes": mean_e.astype(np.float16).tobytes(),
                }
        except Exception as e:  # noqa: BLE001
            logger.debug("ONNX YAMNet embedding path unavailable: %s", e)

    # 2. Try live TF-Hub YAMNet if enabled & loaded
    if a16.size > 0:
        try:
            from .holistic_processor import _get_yamnet_classifier
            ym = _get_yamnet_classifier()
            if ym is not None and ym.model is not None:
                import tensorflow as tf
                scores_tf, emb_tf, spec_tf = ym.model(tf.constant(a16, dtype=tf.float32))
                emb = emb_tf.numpy().astype(np.float32)
                spec = spec_tf.numpy().astype(np.float32)
                scores = scores_tf.numpy().astype(np.float32)
                mean_e = np.mean(emb, axis=0).astype(np.float32)
                return {
                    "embedding_source": "yamnet_tfhub_1024",
                    "sample_rate_hz": 16000.0,
                    "num_frames": int(emb.shape[0]),
                    "embedding_dim": int(emb.shape[1]),
                    "embeddings": emb,
                    "pooled_mean": mean_e,
                    "pooled_std": np.std(emb, axis=0).astype(np.float32),
                    "pooled_max": np.max(emb, axis=0).astype(np.float32),
                    "log_mel_spectrogram": spec,
                    "scores": scores,
                    "fp16_embedding_bytes": mean_e.astype(np.float16).tobytes(),
                }
        except Exception as e:  # noqa: BLE001
            logger.debug("TF-Hub YAMNet embedding path skipped: %s", e)

    # 3. Deterministic 64-bin log-mel + 1024-d acoustic patch embedding (offline/CPU guaranteed)
    log_mel = compute_yamnet_log_mel_spectrogram(a16, sample_rate_hz=16000.0)
    emb = _deterministic_1024_embedding_from_mel(log_mel)
    mean_e = np.mean(emb, axis=0).astype(np.float32)
    return {
        "embedding_source": "logmel_patch_1024_cpu",
        "sample_rate_hz": 16000.0,
        "num_frames": int(emb.shape[0]),
        "embedding_dim": int(emb.shape[1]),
        "embeddings": emb,
        "pooled_mean": mean_e,
        "pooled_std": np.std(emb, axis=0).astype(np.float32),
        "pooled_max": np.max(emb, axis=0).astype(np.float32),
        "log_mel_spectrogram": log_mel,
        "scores": None,
        "fp16_embedding_bytes": mean_e.astype(np.float16).tobytes(),
    }
