import speech_recognition as sr
from gtts import gTTS


def speech_to_text():

    recognizer = sr.Recognizer()

    with sr.Microphone() as source:

        recognizer.adjust_for_ambient_noise(source)

        audio = recognizer.listen(source)

    try:

        text = recognizer.recognize_google(audio)

        return text

    except:

        return ""


def text_to_speech(text):

    tts = gTTS(
        text=text,
        lang="en"
    )

    filename = "question.mp3"

    tts.save(filename)

    return filename