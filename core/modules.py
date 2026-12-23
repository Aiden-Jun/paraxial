import json
import ollama
from PIL import Image
from PIL.ExifTags import TAGS
from fractions import Fraction
from collections import defaultdict
from lingua import LanguageDetectorBuilder
import pycountry


class Modules:
    def __init__(self, img_path):
        self.img_path = img_path

        self.model = None
        self.think = False
        self.context = 8192
        self.detector = (
            LanguageDetectorBuilder
            .from_all_languages()
            .build()
        )
        self.load()

    def load(self):
        with open("config.json", "r") as f:
            config = json.load(f)

        self.model = config.get("model", "qwen3.5:2b")
        self.think = config.get("think", False)
        self.context = config.get("context", 8192)

    def _analysis(self, prompt, temp=0):
        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt,
                 "images": [self.img_path]}
            ],
            options={
                "temperature": temp,
                "num_ctx": self.context
            },
            think=self.think,
        )
        return response["message"]["content"]

    def _stream_analysis(self, prompt):
        stream = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [self.img_path]
                }
            ],
            stream=True,
            think=self.think,
            options={
                "temperature": 0,
                "num_ctx": self.context
            },
        )

        buffer = ""
        lines = []
        seen = set()

        def norm(s):
            return " ".join(s.upper().split())

        for chunk in stream:
            msg = chunk.get("message", {})

            text = msg.get("content") or msg.get("thinking") or ""

            if text:
                print(text, end="", flush=True)

            buffer += text

            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()

                if not line:
                    continue

                key = norm(line)

                if key in seen:
                    return "\n".join(lines)

                seen.add(key)
                lines.append(line)

        last = buffer.strip()
        if last and norm(last) not in seen:
            lines.append(last)

        return "\n".join(lines)\

    def _simple_output(self, text):
        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "user", "content": text}
            ],
            options={
                "temperature": 0,
                "num_ctx": self.context
            },
            think=self.think,
        )
        return response["message"]["content"]

    def _extract(self, target, text):
        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "user",
                 "content": f"Extract {target} from the following text and only output {target} and nothing else:\n{text}"}
            ], options={
                "temperature": 0,
                "num_ctx": self.context
            },
            think=self.think,
        )
        return response["message"]["content"]

    def _multi_extract(self, target, text):
        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "user",
                 "content": f"Extract all {target} from the following text, short items and not phrases or longer, any special markdown stripped including numbered list, just the item name, and output all {target} one per line and nothing else (DO NOT NUMBER or -):\n{text}"}
            ], options={
                "temperature": 0,
                "num_ctx": self.context
            },
            think=self.think,
        )
        return response["message"]["content"]

    @staticmethod
    def to_float(value):
        if isinstance(value, Fraction):
            return float(value)
        return float(value)

    @staticmethod
    def dms_to_decimal(dms, ref):
        degrees = Modules.to_float(dms[0])
        minutes = Modules.to_float(dms[1])
        seconds = Modules.to_float(dms[2])

        decimal = degrees + minutes / 60 + seconds / 3600

        if ref in ["S", "W"]:
            decimal *= -1

        return decimal

    # Modules
    def exif_extraction(self):
        exif_string = ""

        img = Image.open(self.img_path)
        exif_data = img._getexif()
        gps_info = None
        if exif_data:
            for tag_id, value in exif_data.items():
                tag = TAGS.get(tag_id, tag_id)
                if len(str(value)) <= 230:
                    exif_string += f"{tag}: {value}\n"
                if tag == "GPSInfo":
                    gps_info = value

        does_date_exist = self._simple_output(f"Does the following photo metadata include the date in which the photo was taken? (yes/no):\n{exif_string}").lower()
        if does_date_exist == "yes":
            date_exists = True
        else:
            date_exists = False

        if gps_info:
            lat_ref = gps_info.get(1)
            lat = gps_info.get(2)
            lon_ref = gps_info.get(3)
            lon = gps_info.get(4)
            latitude = Modules.dms_to_decimal(lat, lat_ref)
            longitude = Modules.dms_to_decimal(lon, lon_ref)
        else:
            latitude = -1.0
            longitude = -1.0

        if date_exists:
            date_string = self._extract("the date the photo was taken", exif_string)
            date = self._simple_output(f"From the following date string, extract the date (not time) in yyyy-mm-dd format:\n{date_string}")
            time = self._simple_output(f"From the following date string, extract the time (not date) in hh-mm-ss format:\n{date_string}")
            msg = "Date and time extracted successfully."
        else:
            date = "Date not found."
            time = "Time not found."
            msg = "Date and time not found in the photo metadata or the photo does not contain metadata."

        return {"date": date, "time": time, "latitude": latitude, "longitude": longitude, "msg": msg, "exif": exif_string}

    def landmark_recognition(self):
        blurt_analysis = self._analysis("Analyze all landmarks in this image (Not stores, but a type of store) (Like objects and buildings in the image).")
        landmark_list = self._multi_extract("landmarks discussed", blurt_analysis).strip().splitlines()
        return {"msg": "Landmark recognition completed.", "landmarks": landmark_list, "analysis": blurt_analysis}

    def store_recognition(self):
        do_stores_exist = self._analysis(f"Are there stroes or businesses in this image? (Reply only wityh yes/no)").lower()
        if do_stores_exist == "yes":
            msg = "Stores and businesses found."
            blurt_analysis = self._analysis("Analyze all stores and businesses in this image.")
            store_list = self._multi_extract("stores and businesses", blurt_analysis).strip().splitlines()
        else:
            msg = "No stores or businesses found."
            blurt_analysis = None
            store_list = []
        return {"msg": msg, "stores": store_list, "analysis": blurt_analysis}

    def architecture_recognition(self):
        blurt_analysis = self._analysis("Analyze all the type of architectures seen in this image.")
        store_list = self._multi_extract("architecture types", blurt_analysis).strip().splitlines()
        return {"msg": "Architecture recognition completed.", "types": store_list, "analysis": blurt_analysis}

    def text_detection(self):
        do_texts_exist = self._analysis(f"Are there texts in this image? (Reply only with yes/no)").lower()
        if do_texts_exist != "yes":
            return {"msg": "No text found in the image.", "texts": [], "language": None, "prob": None}    

        texts_used = self._stream_analysis("Extract 10 most important texts (Not including numbers) from this image, one in each line without numbering or -. Only the texts, nothing else. Say only the extracted 10 texts.").strip().splitlines()
        print(f"Extraction complete: {texts_used}")

        language_counter = defaultdict(int)
        language_prob_sum = defaultdict(float)
        valid_texts = []
        for text in texts_used:
            text = text.strip()
            if not text:
                continue
            result = self.detector.detect_language_of(text)
            if result is None:
                continue
            lang = result.iso_code_639_1.name.lower()
            confidence = self.detector.compute_language_confidence(text, result)
            language_counter[lang] += 1
            language_prob_sum[lang] += confidence
            valid_texts.append(text)
        if not language_counter:
            return {"msg": "No valid text detected.", "texts": [], "language": None, "prob": None}

        sorted_langs = sorted(
            language_counter.items(),
            key=lambda x: x[1],
            reverse=True
        )

        first_code = sorted_langs[0][0]
        first_prob = language_prob_sum[first_code] / language_counter[first_code]

        first_obj = pycountry.languages.get(alpha_2=first_code)
        first_lang = first_obj.name if first_obj else first_code

        second_lang = None
        second_prob = None

        if len(sorted_langs) > 1:
            second_code = sorted_langs[1][0]
            second_prob = (
                    language_prob_sum[second_code]
                    / language_counter[second_code]
            )

            second_obj = pycountry.languages.get(alpha_2=second_code)
            second_lang = second_obj.name if second_obj else second_code

        return {"msg": "Text detection completed.", "texts": valid_texts, "language": first_lang, "prob": first_prob, "second language": second_lang, "second prob": second_prob}

    def weather_time_recognition(self):
        blurt_analysis = self._analysis("Analyze and find the weather and time in this image.")
        weather_string = self._extract("the weather", blurt_analysis)
        time_string = self._extract("the time", blurt_analysis)
        return {"msg": "Weather and time recognition completed.", "weather": weather_string, "time": time_string, "analysis": blurt_analysis}

    def generate_candidates(self, date, time, latitude, longitude, landmarks, stores, architectures, texts, lang, lang_confidence, weather, time_of_day):
        if latitude == -1.0 and longitude == -1.0:
            location_info = "No GPS coordinates found."
        else:
            location_info = f"GPS coordinates from EXIF: Latitude {latitude}, Longitude {longitude}."
        full_analysis_text = f"EXIF Date: {date}\nEXIF Time: {time}\n{location_info}\nLandmarks: {', '.join(landmarks)}\nStores: {', '.join(stores)}\nArchitectures: {', '.join(architectures)}\nTexts: {', '.join(texts)}\nLanguage: {lang} (Confidence: {lang_confidence})\nWeather: {weather}\nTime of Day: {time_of_day}"
        self.context += 1024
        
        candidates = []
        for _ in range(5):
            self._analysis(full_analysis_text + "\nBased on the above information and the photo, give me a possible location where the photo was taken. The location can either be at the precision of a street, a city, or a country. If you output a street, also output the city and the country. Also state how confident you are in your guess.", temp=0.4)
            # Extract details
            location_type = self._extract("the type of the location (Output only street/city/country)", full_analysis_text).lower()
            street = "Unknown",
            city = "Unknown",
            country = "Unknown"

            if location_type == "street":
                street = self._extract("the street name (Only the street name, not city or country)", full_analysis_text)
            elif location_type in ["city", "street"]:
                city = self._extract("the city name (Only the city name, not street or country)", full_analysis_text)
            elif location_type in ["country", "city", "street"]:
                country = self._extract("the country name (Only the country name, not street or city)", full_analysis_text)
            candidate = {"location": f"{street}, {city}, {country}", "type": location_type, "reasoning": full_analysis_text}
            candidates.append(candidate)
        
        self.context -= 1024
        return {"msg": "Candidate generation completed.", "candidates": candidates}