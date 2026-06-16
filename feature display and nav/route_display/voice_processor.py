from faster_whisper import WhisperModel
from rapidfuzz import process, fuzz
import sounddevice as sd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import json
import re
# Your fixed list of valid villages
VILLAGES = [
    "A Kudikadu", "Aiyilur", "Alambadi", "Allinagaram", "Ammapalayam", "Anukkur", 
    "Aranarai", "Arumbavur", "Arunagirimangalam", "Ayyalur", "Bommanapadi", 
    "Brammadesam", "Bujangarayanallur", "Chatramanai", "Chettikulam", "Elambalur", 
    "Elanthalapatty", "Elanthankuzhi", "Eraiyur", "Esanai", "Eachampatti", 
    "Eraiyasamuthiram", "Kalarampatti", "Kalpadi", "Keelakkarai", "Koothanur", 
    "Kurumbalur", "Ladapuram", "Mangalam", "Mavilangai", "Melapuliyur", "Nochiyam", 
    "Nallarikkai", "Nerkunam", "Odhiyam", "Padalur", "Pandagapadi", "Pasumbalur", 
    "Peraiyur", "Perambalur", "Periyavadagarai", "Pimbalur", "Poolambadi", 
    "Pudunaduvalur", "Pudukkuruchi", "Pulambadi", "Ramalingapuram", "Renganathapuram", 
    "Sengunam", "Siruvanur", "Siruvayalur", "Sathanur", "Thambirampatti", "Thuraiyur", 
    "Thondamandurai", "V Kalathur", "Vadakkumadevi", "Veppanthattai", "Vellamuthur", 
    "Vellur", "Velur", "Venbavur", "Vengalam", "Vellaripalayam"
]


# ---------------------------------------------------------------------
# Fuzzy correction utilities
# ---------------------------------------------------------------------
def correct_place_name(name, valid_names, threshold=35):
    """
    Finds the best fuzzy match for a place name from a list of valid names.
    """
    match, score, _ = process.extractOne(name, valid_names, scorer=fuzz.WRatio)
    return match if score >= threshold else name

def correct_transcription_text(text):
    """
    Cleans common whisper errors, focusing only on constraint-related words.
    Village names are corrected *after* T5 extraction using fuzzy matching.
    """
    text = text.lower().strip()
    text = text.rstrip(".,")
    return text
'''
    # --- MODIFIED ---
    # Only correct "toll booth" related phrases.
    # Village names like "veepan thattai" are removed from here.
    replacements = {
        "tall boots": "toll booths",
        "tall booth": "toll booth",
        "no tall": "no toll",
        "no tall boots": "no toll booths",
        "tool booth": "toll booth",
        "avoid tall": "no toll",
        "avoid tool": "no toll",
    }
    for wrong, right in replacements.items():
        text = text.replace(wrong, right)
    return text
'''
# ---------------------------------------------------------------------
# Voice Processor Class
# ---------------------------------------------------------------------
class VoiceProcessor:
    def __init__(self, model_size="base", village_list=None):
        print(f"Loading Faster Whisper model: {model_size}...")
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        
        # --- ADD THIS ---
        # Create a prompt string to help Whisper recognize your village names
        if village_list:
            self.whisper_prompt = f"The user will talk about locations including: {', '.join(village_list)}."
        else:
            self.whisper_prompt = None
        # --- END ADD ---
            
        print("Faster Whisper initialized successfully!")
    

    def listen_and_transcribe(self, duration=5, sample_rate=16000):
        print("Adjusting for ambient noise... Please be quiet.")
        sd.sleep(1000)
        print("Listening for command...")

        # Record mono 1D float array
        audio_data = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32"
        )
        sd.wait()

        # Flatten audio (avoid (N,1) 2D shape)
        audio_data = audio_data.flatten()

        # Clip length to safety (avoid excess memory use)
        if len(audio_data) > sample_rate * 60:  # > 60 seconds protection
            audio_data = audio_data[:sample_rate * 60]

        print(f"Audio captured ({len(audio_data)/sample_rate:.2f}s). Transcribing...")

        # Transcribe safely
        segments, _ = self.model.transcribe(
            audio_data, 
            language="en", 
            initial_prompt=self.whisper_prompt  # Pass the hint here
        )
        text = " ".join([segment.text for segment in segments]).strip()

        # Clean text
        text = correct_transcription_text(text)
        print(f"Cleaned Transcription: {text}")
        return text

'''
# ---------------------------------------------------------------------
# Query Processor Class (Integrating with Flan-T5)
# ---------------------------------------------------------------------
class QueryProcessor:
    def __init__(self, model_name="google/flan-t5-large"):
        print(f"Loading model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # --- FIX 1 ---
        # Remove device_map="auto" and force to "cpu"
        print("Forcing model to CPU. This may take a moment...")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to("cpu")
        print("T5 model loaded successfully!")

    def parse_query(self, user_text):
        """
        Convert transcribed text into structured command using Flan-T5
        with a robust few-shot prompt.
        """
        
        # --- FIX 2: Add more examples for the 'base' model ---
        prompt = f"""
    Extract the start point, end point, and constraints from the text.
    Format as 'Start; End; Constraints'.
    If no constraints are found, use 'None'.
    If multiple constraints are found, separate them with a comma.

    Text: "i want to go from velur to segunam with no toll booths"
    Output: velur; segunam; no toll booths

    Text: "i want to go from pimbalur to padalur"
    Output: pimbalur; padalur; None

    Text: "how do i get to pallapatti from valasaiyur"
    Output: pallapatti; valasaiyur; None

    Text: "travel from arumbavur to esanai"
    Output: arumbavur; esanai; None

    Text: "Find a path from Point A to Point B avoiding highways and using two-lane roads."
    Output: Point A; Point B; avoiding highways, two-lane roads
    
    Text: "I want to go from velur to segunam"
    Output: velur; segunam; None

    Text: "{user_text}"
    Output:
    """
        # --- FIX 2 ---
        # Force inputs to "cpu" as well
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cpu")
        # --- END FIX 2 ---
        outputs = self.model.generate(**inputs, max_new_tokens=50)
        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        print(f"T5 Raw Output: '{result}'")

        # --- NEW, SIMPLIFIED LOGIC ---
        
        # 1. Parse all three parts from the T5 output
        parts = [p.strip() for p in result.split(";")]
        
        if len(parts) == 3:
            # 2. Apply fuzzy matching to locations
            start = correct_place_name(parts[0], VILLAGES)
            end = correct_place_name(parts[1], VILLAGES)
            
            # 3. Process the constraints part
            constraints_raw = parts[2]
            constraints = []
            
            if constraints_raw.lower() != 'none':
                # Split constraints if there are multiple (we told T5 to use a comma)
                constraints = [c.strip() for c in constraints_raw.split(',')]
                
            structured = {
                "start_point": start,
                "end_point": end,
                "constraints": constraints # This is now a list
            }
            print(f"Parsed Request: {structured}")
            return structured
            
        print(f"Error: T5 output '{result}' could not be parsed into 'Start; End; Constraints'.")
        return None
'''
# ---------------------------------------------------------------------
# Query Parsing (Regex)
# ---------------------------------------------------------------------
def parse_query(user_text, valid_villages):
    """
    Parses the user text using regex for high reliability and speed.
    """
    user_text = user_text.lower()
    start = None
    end = None
    constraints = []

    # --- 1. Find constraints (NEW FUZZY LOGIC) ---
    # We check if any part of the text is a "fuzzy match" for our constraints.
    # This is very robust to misspellings like "not all boots".
    
    # Check for "no toll"
    # fuzz.partial_ratio finds the best fuzzy match *inside* the user_text.
    toll_score = fuzz.partial_ratio("no toll", user_text, score_cutoff=60)
    
    # Check for "avoid highways"
    highway_score = fuzz.partial_ratio("avoid highways", user_text, score_cutoff=60)

    if toll_score:
        constraints.append("no toll booths")
    
    if highway_score:
        constraints.append("avoiding highways")
    # --- END NEW LOGIC ---
    # 2. Extract locations
    # The (.*?) is a non-greedy match for the place name
    
    # Pattern 1: "from [START] to [END]"
    match1 = re.search(r"from (.*?) to (.*)", user_text)
    
    # Pattern 2: "to [END] from [START]" (like "how do i get to...")
    match2 = re.search(r"to (.*?) from (.*)", user_text)

    if match1:
        start_raw = match1.group(1)
        end_raw = match1.group(2)
        # Clean up any constraints that got grabbed
        start = start_raw.split(" with")[0].split(" avoid")[0].strip()
        end = end_raw.split(" with")[0].split(" avoid")[0].strip()
    
    elif match2:
        end_raw = match2.group(1)
        start_raw = match2.group(2)
        # Clean up
        start = start_raw.split(" with")[0].split(" avoid")[0].strip()
        end = end_raw.split(" with")[0].split(" avoid")[0].strip()

    if start and end:
        # 3. Fuzzy match the results
        structured = {
            "start_point": correct_place_name(start, valid_villages),
            "end_point": correct_place_name(end, valid_villages),
            "constraints": constraints
        }
        print(f"Parsed Request (Regex): {structured}")
        return structured

    print(f"Error: Could not parse 'from' and 'to' from query: {user_text}")
    return None
# ---------------------------------------------------------------------
# Main execution loop
# ---------------------------------------------------------------------
if __name__ == "__main__":
    try:
        # Initialize models (this might take a moment)
        voice_processor = VoiceProcessor(model_size="base", village_list=VILLAGES)
        #query_processor = QueryProcessor(model_name="google/flan-t5-small") # Using base for faster loading

        while True:
            try:
                # 1. Listen and Transcribe
                raw_text = voice_processor.listen_and_transcribe(duration=7)

                if not raw_text or len(raw_text) < 3:
                    print("No speech detected. Please try again.")
                    continue

                # 2. Parse into structured data
                #command = query_processor.parse_query(raw_text)
                command = parse_query(raw_text, VILLAGES)
                if command:
                    print("\n--- FINAL COMMAND ---")
                    print(json.dumps(command, indent=2))
                    print("-----------------------\n")
                else:
                    print("Could not understand the start and end points. Please try again.")

            except Exception as e:
                print(f"An error occurred in the loop: {e}")
            
            # Wait for next command
            input("Press Enter to record a new command (or Ctrl+C to exit)...")

    except KeyboardInterrupt:
        print("\nExiting application.")
    except Exception as e:
        print(f"A critical error occurred: {e}")
