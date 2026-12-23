"""Quick typed questions for the decision model."""

from PIL import Image

from .records import Clues, Triage

SURE = 0.5
QUESTIONS = {
    "indoor": {"type": "noul", "instructions": "Was this photo taken indoors?"},
    "landmark": {"type": "noul", "instructions": "Does the photo show a famous or distinctive landmark?"},
    "setting": {"type": "choice", "instructions": "What kind of area is this?", "criteria": {
        "urban": "Dense city streets or tall buildings", "suburban": "Houses and low-density streets",
        "rural": "Villages, farmland or country roads", "natural": "Nature with few or no buildings",
        "unknown": "Can't tell from the photo"}},
    "driving": {"type": "choice", "instructions": "Which side of the road does traffic drive on?", "criteria": {
        "left": "Traffic keeps left", "right": "Traffic keeps right",
        "unknown": "No clear traffic or road view, can't tell"}},
    "daylight": {"type": "choice", "instructions": "Is it day or night outside?", "criteria": {
        "day": "The sky or scene is lit by daylight", "night": "It is dark outside",
        "unknown": "Twilight, or can't tell"}},
    "weather": {"type": "choice", "instructions": "What is the weather?", "criteria": {
        "clear": "Blue sky or strong sun", "cloudy": "Overcast", "rain": "Rain or wet from rain",
        "snow": "Falling or lying snow", "fog": "Fog or mist", "unknown": "Can't tell"}},
}


def triage(image: Image.Image, clues: Clues, decider) -> Triage | None:
    state = {"context": "One photo is attached. Judge only what is visible in it.",
             "signs": [line.text for line in clues.lines[:15]]}
    answers = decider.ask(state, QUESTIONS, image)
    if answers is None:
        return None

    def pick(name: str) -> str:
        answer = answers[name]
        return answer.choice if answer.probabilities.get(answer.choice, 0) >= SURE else "unknown"

    return Triage(indoor=answers["indoor"].noul, landmark=answers["landmark"].noul,
                  setting=pick("setting"), driving=pick("driving"),
                  daylight=pick("daylight"), weather=pick("weather"))
