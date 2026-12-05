"""Sahaaya's single-process FastAPI voice workflow."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import threading
import traceback
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Literal
from urllib.parse import parse_qs, urlencode, urlparse

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from twilio.base.exceptions import TwilioException
from twilio.request_validator import RequestValidator
from twilio.rest import Client
from twilio.twiml.voice_response import VoiceResponse


load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sahaaya")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
GUARDIAN_PHONE = os.getenv("GUARDIAN_PHONE")
PUBLIC_URL = os.getenv("PUBLIC_URL")
VAPI_API_KEY = os.getenv("VAPI_API_KEY")
VAPI_PHONE_NUMBER_ID = os.getenv("VAPI_PHONE_NUMBER_ID")

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "index.html"
SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"
VAPI_CALL_URL = "https://api.vapi.ai/call"
GEMINI_MODEL = "gemini-3.5-flash-lite"
MAX_RECORDING_BYTES = 15 * 1024 * 1024
MAX_CALL_LOGS = 500
MAX_MEDICATION_REMINDERS = 500
MAX_TTS_CACHE_ENTRIES = 128
MAX_TTS_AUDIO_BYTES = 8 * 1024 * 1024
MAX_TTS_CACHE_BYTES = 32 * 1024 * 1024

# Counts represent today's capacity. Tomorrow's appointments are tracked separately.
DOCTOR_SLOTS: dict[str, dict[str, Any]] = {
    "Dr. Ramesh Shetty": {
        "id": "shetty", "department": "Orthopedics", "booked": 4,
        "capacity": 6, "booked_tomorrow": 0, "next_slot": "Tomorrow 9:00 AM",
        "next_slots": ["Tomorrow 9:30 AM", "Tomorrow 10:00 AM"],
        "open_today_slots": ["Today 4:30 PM", "Today 5:00 PM"], "active_today": True,
    },
    "Dr. Kavitha Rao": {
        "id": "rao", "department": "General Medicine", "booked": 6,
        "capacity": 6, "booked_tomorrow": 1, "next_slot": "Tomorrow 11:00 AM",
        "next_slots": ["Tomorrow 11:30 AM", "Tomorrow 12:00 PM"],
        "open_today_slots": [], "active_today": True,
    },
    "Dr. Arvind Nair": {
        "id": "nair", "department": "Cardiology", "booked": 3,
        "capacity": 5, "booked_tomorrow": 0, "next_slot": "Tomorrow 9:30 AM",
        "next_slots": ["Tomorrow 10:00 AM", "Tomorrow 10:30 AM"],
        "open_today_slots": ["Today 4:00 PM", "Today 4:30 PM"], "active_today": True,
    },
    "Dr. Deshmukh": {
        "id": "deshmukh", "department": "Orthopedics", "booked": 0,
        "capacity": 6, "booked_tomorrow": 1, "next_slot": "Tomorrow 11:30 AM",
        "next_slots": ["Tomorrow 12:00 PM", "Tomorrow 12:30 PM"],
        "open_today_slots": [], "active_today": False,
    },
    "Dr. Shah": {
        "id": "shah", "department": "Outpatient Care", "booked": 0,
        "capacity": 5, "booked_tomorrow": 1, "next_slot": "Tomorrow 10:45 AM",
        "next_slots": ["Tomorrow 11:15 AM", "Tomorrow 11:45 AM"],
        "open_today_slots": [], "active_today": False,
    },
}

CALL_LOGS: list[dict[str, Any]] = []
STATE_LOCK = threading.RLock()
TTS_CACHE: dict[tuple[str, str], str] = {}
TTS_CACHE_LOCK = threading.Lock()
TTS_IN_FLIGHT: dict[tuple[str, str], threading.Event] = {}
MEDICATION_REMINDERS: list[dict[str, Any]] = [
    {
        "id": "demo-annapurna",
        "patient_name": "Annapurna Rao",
        "phone": "+910000000001",
        "guardian_phone": "+910000000101",
        "language": "Kannada",
        "medicine": "Blood pressure tablet · 1 tablet after breakfast",
        "time": "08:00 AM",
        "status": "Scheduled",
        "demo": True,
    },
    {
        "id": "demo-meenakshi",
        "patient_name": "Meenakshi Amma",
        "phone": "+910000000002",
        "guardian_phone": "+910000000102",
        "language": "Tamil",
        "medicine": "Blood sugar tablet · as prescribed",
        "time": "09:00 AM",
        "status": "Taken",
        "responded_at": "Today · 09:04 AM",
        "demo": True,
    },
    {
        "id": "demo-lakshmi",
        "patient_name": "Lakshmi Devi",
        "phone": "+910000000003",
        "guardian_phone": "+910000000103",
        "language": "Hindi",
        "medicine": "Heart medication · evening dose",
        "time": "06:00 PM",
        "status": "Missed",
        "responded_at": "Today · 06:12 PM",
        "guardian_notification_status": "Demo only",
        "demo": True,
    },
]

LANGUAGE_CODES = {
    "Kannada": "kn-IN",
    "Hindi": "hi-IN",
    "Tamil": "ta-IN",
    "Telugu": "te-IN",
    "Marathi": "mr-IN",
    "Bengali": "bn-IN",
    "Gujarati": "gu-IN",
}

VOICE_LANGUAGES = {
    "kn-in": ("Kannada", "kn-IN"),
    "hi-in": ("Hindi", "hi-IN"),
    "ta-in": ("Tamil", "ta-IN"),
    "te-in": ("Telugu", "te-IN"),
    "mr-in": ("Marathi", "mr-IN"),
    "bn-in": ("Bengali", "bn-IN"),
    "gu-in": ("Gujarati", "gu-IN"),
    "en-in": ("English", "en-IN"),
}

REMINDER_PROMPTS = {
    "Kannada": "ನಮಸ್ಕಾರ. ಇದು ನಿಮ್ಮ ಔಷಧಿ ನೆನಪಿಸುವ ಕರೆ. ನಿಮ್ಮ ಮಾತ್ರೆ ತೆಗೆದುಕೊಂಡಿದ್ದರೆ 1 ಒತ್ತಿರಿ. ತೆಗೆದುಕೊಳ್ಳದಿದ್ದರೆ 2 ಒತ್ತಿರಿ.",
    "Hindi": "नमस्ते। यह आपकी दवा लेने की याद दिलाने के लिए कॉल है। अगर आपने अपनी गोली ले ली है, तो 1 दबाएँ। अगर नहीं ली है, तो 2 दबाएँ।",
    "Tamil": "வணக்கம். இது உங்கள் மருந்தை நினைவூட்டும் அழைப்பு. மாத்திரையை எடுத்திருந்தால் 1-ஐ அழுத்தவும். எடுக்கவில்லை என்றால் 2-ஐ அழுத்தவும்.",
    "Telugu": "నమస్కారం. ఇది మీ మందు గుర్తు చేసే కాల్. మీ మాత్ర వేసుకుని ఉంటే 1 నొక్కండి. వేసుకోకపోతే 2 నొక్కండి.",
    "Marathi": "नमस्कार. हा तुमच्या औषधाची आठवण करून देणारा कॉल आहे. गोळी घेतली असल्यास 1 दाबा. घेतली नसल्यास 2 दाबा.",
    "Bengali": "নমস্কার। এটি আপনার ওষুধের কথা মনে করিয়ে দেওয়ার কল। ওষুধ খেয়ে থাকলে ১ চাপুন। না খেয়ে থাকলে ২ চাপুন।",
    "Gujarati": "નમસ્તે. આ તમારી દવાની યાદ અપાવતો ફોન છે. તમારી ગોળી લીધી હોય તો 1 દબાવો. ન લીધી હોય તો 2 દબાવો.",
}

reminder_scheduler_task: asyncio.Task[None] | None = None


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    global reminder_scheduler_task
    reminder_scheduler_task = asyncio.create_task(
        _medication_reminder_scheduler(),
        name="sahaaya-medication-reminder-scheduler",
    )
    logger.info("Medication reminder auto-scheduler started (15-second interval).")
    try:
        yield
    finally:
        if reminder_scheduler_task is not None:
            reminder_scheduler_task.cancel()
            try:
                await reminder_scheduler_task
            except asyncio.CancelledError:
                pass
        reminder_scheduler_task = None


app = FastAPI(title="Sahaaya Voice Backend", version="1.0.0", lifespan=lifespan)


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2500)
    language: str = Field(min_length=1, max_length=32)


class MedicationReminderRequest(BaseModel):
    patient_name: str = Field(min_length=1, max_length=100)
    phone: str = Field(min_length=1, max_length=32)
    guardian_phone: str = Field(min_length=1, max_length=32)
    language: str = Field(min_length=1, max_length=32)
    medicine: str = Field(min_length=1, max_length=250)
    time: str = Field(min_length=1, max_length=20)


class MedicationReminderResponse(BaseModel):
    status: Literal["Taken", "Missed", "Refill Needed"]


class ReminderCallError(RuntimeError):
    pass


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Required environment variable {name} is not configured.")
    return value


def _generate_sarvam_tts(text: str, language_code: str) -> str:
    api_key = _required_env("SARVAM_API_KEY")
    try:
        response = requests.post(
            SARVAM_TTS_URL,
            headers={"api-subscription-key": api_key},
            json={
                "inputs": [text],
                "target_language_code": language_code,
                "speaker": "priya",
                "model": "bulbul:v3",
            },
            timeout=(10, 60),
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException:
        logger.exception("Sarvam text-to-speech request failed.")
        raise
    except ValueError as exc:
        logger.exception("Sarvam returned an invalid text-to-speech response.")
        raise RuntimeError("Speech generation returned invalid data.") from exc

    if not isinstance(payload, dict):
        raise RuntimeError("Sarvam returned an invalid text-to-speech response.")
    audios = payload.get("audios")
    audio = audios[0] if isinstance(audios, list) and audios else payload.get("audio")
    if not isinstance(audio, str) or not audio:
        raise RuntimeError("Sarvam did not return generated audio.")
    try:
        decoded_audio = base64.b64decode(audio, validate=True)
    except (ValueError, base64.binascii.Error) as exc:
        raise RuntimeError("Sarvam returned invalid base64 audio.") from exc
    if not decoded_audio:
        raise RuntimeError("Sarvam returned empty audio.")
    if len(decoded_audio) > MAX_TTS_AUDIO_BYTES:
        raise RuntimeError("Sarvam audio exceeds the configured size limit.")
    return audio


def _get_cached_sarvam_tts(text: str, language_code: str) -> tuple[str, bool]:
    cache_key = (language_code, text)
    with TTS_CACHE_LOCK:
        cached_audio = TTS_CACHE.get(cache_key)
        if cached_audio is not None:
            return cached_audio, True
        pending = TTS_IN_FLIGHT.get(cache_key)
        is_generator = pending is None
        if is_generator:
            pending = threading.Event()
            TTS_IN_FLIGHT[cache_key] = pending

    if not is_generator:
        if not pending.wait(timeout=75):
            raise HTTPException(status_code=504, detail="Speech generation timed out.")
        with TTS_CACHE_LOCK:
            cached_audio = TTS_CACHE.get(cache_key)
        if cached_audio is None:
            raise HTTPException(status_code=502, detail="Speech generation failed.")
        return cached_audio, True

    try:
        audio = _generate_sarvam_tts(text, language_code)
        with TTS_CACHE_LOCK:
            while TTS_CACHE and (
                len(TTS_CACHE) >= MAX_TTS_CACHE_ENTRIES
                or sum(len(value) for value in TTS_CACHE.values()) + len(audio) > MAX_TTS_CACHE_BYTES
            ):
                TTS_CACHE.pop(next(iter(TTS_CACHE)))
            if len(audio) <= MAX_TTS_CACHE_BYTES:
                TTS_CACHE[cache_key] = audio
        return audio, False
    finally:
        with TTS_CACHE_LOCK:
            pending = TTS_IN_FLIGHT.pop(cache_key, None)
            if pending is not None:
                pending.set()


def _twiml_response(message: str) -> Response:
    response = VoiceResponse()
    response.say(message, language="en-IN")
    response.hangup()
    return Response(content=str(response), media_type="application/xml")


async def _twilio_form(request: Request) -> dict[str, str]:
    body = await request.body()
    parsed = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
    return {key: values[-1] for key, values in parsed.items()}


def _validate_twilio_request(request: Request, fields: dict[str, str]) -> None:
    try:
        auth_token = _required_env("TWILIO_AUTH_TOKEN")
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    signature = request.headers.get("X-Twilio-Signature", "")
    validator = RequestValidator(auth_token)
    if not signature or not validator.validate(str(request.url), fields, signature):
        raise HTTPException(status_code=403, detail="Invalid Twilio webhook signature.")


def _twilio_recording_audio_url(recording_url: str) -> str:
    parsed = urlparse(recording_url)
    if parsed.scheme != "https" or parsed.hostname != "api.twilio.com":
        raise ValueError("Recording URL must be an HTTPS Twilio recording URL.")
    if parsed.username or parsed.password or parsed.port:
        raise ValueError("Recording URL contains an unsupported authority.")

    recording_path = parsed.path
    if not recording_path.endswith(".wav"):
        recording_path += ".wav"
    return parsed._replace(path=recording_path, query="", fragment="").geturl()


def _download_recording(recording_url: str) -> bytes:
    audio_url = _twilio_recording_audio_url(recording_url)

    account_sid = _required_env("TWILIO_ACCOUNT_SID")
    auth_token = _required_env("TWILIO_AUTH_TOKEN")
    with requests.get(
        audio_url,
        auth=(account_sid, auth_token),
        stream=True,
        timeout=(10, 30),
    ) as audio_response:
        audio_response.raise_for_status()
        content_length = audio_response.headers.get("Content-Length")
        if content_length and int(content_length) > MAX_RECORDING_BYTES:
            raise ValueError("Twilio recording exceeds the configured size limit.")
        chunks: list[bytes] = []
        total_bytes = 0
        for chunk in audio_response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > MAX_RECORDING_BYTES:
                raise ValueError("Twilio recording exceeds the configured size limit.")
            chunks.append(chunk)

    audio = b"".join(chunks)
    if not audio:
        raise ValueError("Twilio returned an empty voice recording.")
    return audio


def _transcribe_audio(
    audio: bytes,
    filename: str = "patient-request.wav",
    content_type: str = "audio/wav",
    *,
    model: str = "saaras:v3",
    mode: str | None = None,
) -> tuple[str, str]:
    api_key = _required_env("SARVAM_API_KEY")
    data = {"model": model, "language_code": "unknown"}
    if mode is not None:
        data["mode"] = mode
    try:
        resp = requests.post(
            SARVAM_STT_URL,
            headers={"api-subscription-key": api_key},
            data=data,
            files={"file": (filename or "recording.webm", audio, content_type or "audio/webm")},
            timeout=(10, 90),
        )
        print("SARVAM STT:", resp.status_code, resp.text)
        if model == "saaras:v4" and mode == "transcribe" and resp.status_code == 400:
            resp = requests.post(
                SARVAM_STT_URL,
                headers={"api-subscription-key": api_key},
                data={"model": "saaras:v3", "language_code": "unknown"},
                files={"file": (filename or "recording.webm", audio, content_type or "audio/webm")},
                timeout=(10, 90),
            )
            print("SARVAM STT:", resp.status_code, resp.text)
        if resp.status_code != 200:
            raise RuntimeError(f"Sarvam STT failed (HTTP {resp.status_code}): {resp.text}")
        payload = resp.json()
    except requests.RequestException:
        logger.exception("Sarvam transcription request failed.")
        raise
    except ValueError as exc:
        logger.exception("Sarvam returned an invalid transcription response.")
        raise RuntimeError("Speech transcription returned invalid data.") from exc

    transcript = payload.get("transcript")
    language_code = str(payload.get("language_code", "unknown")).strip()
    if not isinstance(transcript, str) or not transcript.strip():
        raise RuntimeError("Sarvam did not return a transcript.")
    return transcript, language_code


def _doctor_schedule_snapshot() -> dict[str, dict[str, Any]]:
    with STATE_LOCK:
        return {
            name: {
                key: value.copy() if isinstance(value, list) else value
                for key, value in schedule.items()
            }
            for name, schedule in DOCTOR_SLOTS.items()
        }


def _classify_request(transcript: str, caller_phone: str, language_code: str) -> dict[str, Any]:
    api_key = _required_env("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)
    schedule = _doctor_schedule_snapshot()
    language_names = ", ".join(LANGUAGE_CODES)
    prompt = f"""
You are classifying a patient request transcribed from a phone call. The caller may be
elderly. Supported languages are {language_names}. Return ONLY a JSON object with:
intent (one of "Appointment Booked", "Slot-Full / Rescheduled",
"Appointment Details Needed", "Medicine Refill", "Urgent Triage"),
language (one supported language name), patient_name (string or
"Unknown caller"), age (integer or null), doctor (an exact doctor key from the schedule
or null), appointment_day ("Today", "Tomorrow", or null), appointment_time (time string
or null), alternative_accepted (boolean; true only if the caller explicitly accepted
or authorized an alternative in the transcript), chief_complaint (short English text),
summary (concise English summary of the request and outcome), detail (short operational
status), confirmation (warm concise spoken response in the caller's language),
guardian_update (concise English SMS/WhatsApp message), urgent (boolean).

Rules:
- Available doctors and current schedule/capacity:
{json.dumps(schedule, ensure_ascii=False)}
- NEVER say a doctor is full if `booked < capacity` (e.g. Dr. Ramesh Shetty is 4/6 with 2 slots open today—offer today's open slot, NOT tomorrow's!). Only say full when `booked >= capacity` (such as Dr. Kavitha Rao at 6/6).
- Only book when the transcript requests an appointment. Select a doctor from this
  schedule and honor its current capacity and listed next slots; never invent availability.
- When a doctor has open_today_slots, offer and book one of those slots for a Today request.
- An appointment is booked only after the caller has provided or explicitly selected all
  five: an exact doctor, a specific preferred/accepted slot time, the patient's real name,
  the patient's age, and an actual reason or symptom (for example, knee pain, fever, or a
  general check-up).
- If any required detail is missing from the transcript, set intent to
  "Appointment Details Needed", do not claim a booking, and ask for the missing detail in
  the caller's language in one short sentence. If the patient's name, age, or reason is
  missing, ask for exactly those missing details. Never book with "Unknown caller" or
  substitute "Voice consultation" for a reason.
- Only set chief_complaint to a reason the caller actually stated; do not infer one.
- Never invent a doctor or claim a booking unless that doctor exists in the schedule.
- For a full doctor, offer the listed next_slot. Book it only if the transcript explicitly
  authorizes or accepts that alternative; otherwise create a priority waitlist alert.
- Do not infer consent to an alternative that is not present in the transcript.
- A medicine refill is a request only; do not claim a pharmacy dispatched it unless the
  transcript or connected system confirms dispatch.
- Treat reports of serious symptoms as urgent and request an immediate nurse callback.
- Do not invent medication names, doses, diagnoses, guardian details, or patient age.
- Caller phone: {caller_phone}
- Sarvam language code: {language_code}
- Transcript: {transcript}
"""
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        text = (response.text or "").strip()
        result = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.exception("Gemini returned invalid structured call data.")
        raise RuntimeError("Intent classification returned invalid data.") from exc
    except Exception:
        logger.exception("Gemini intent classification failed.")
        raise

    if not isinstance(result, dict):
        raise RuntimeError("Intent classification did not return a JSON object.")
    return result


def _combined_conversation_context(
    history: list[dict[str, str]],
    transcript: str,
) -> str:
    turns = [f"{turn['role']}: {turn['text']}" for turn in history]
    turns.append(f"patient: {transcript}")
    return "\n".join(turns)


def _generate_live_voice_turn(
    history: list[dict[str, str]],
    transcript: str,
    language_code: str,
    detected_language: str,
) -> dict[str, Any]:
    client = genai.Client(api_key=_required_env("GEMINI_API_KEY"))
    schedule = _doctor_schedule_snapshot()
    conversation_context = _combined_conversation_context(history, transcript)
    language_names = ", ".join([*LANGUAGE_CODES, "English"])
    prompt = f"""
You are Sahaaya, a warm, natural, multi-turn hospital voice receptionist speaking
directly with an older patient. Continue the conversation using the supplied history.
Support Kannada, Hindi, Tamil, Telugu, Marathi, Bengali, Gujarati, and English,
including code-mixed speech. Supported language names: {language_names}.
Detected language: {detected_language}.

Return ONLY a JSON object with:
- reply_text: a concise, warm reply in the patient's native script
- language: one supported language name
- done: boolean
- structured_result: an object with the same fields as the call classifier:
  intent ("Appointment Booked", "Slot-Full / Rescheduled", "Appointment Details Needed",
  "Medicine Refill", or "Urgent Triage"), language, patient_name, age, doctor, appointment_day,
  appointment_time, alternative_accepted, chief_complaint, summary, detail,
  confirmation, guardian_update, urgent.

Conversation rules:
- You MUST write `reply_text` in the patient's detected language (`{detected_language}` in native script, e.g. Hindi Devanagari or Kannada script)—NEVER reply in English unless the detected language is English. Use the conversation history to remember what the patient already asked (such as which doctor they requested) and complete multi-turn slot confirmation when they say yes/confirm.
- Ask one clear question at a time. Gather missing details naturally and negotiate
  alternatives conversationally; do not make the patient type or repeat known details.
- Before an appointment can be marked booked, the conversation history must establish
  all five: exact doctor name, specific preferred/accepted slot time, patient's real name,
  patient's age, and actual reason or symptom (for example, knee pain, fever, or a general
  check-up). Use the current turn AND all conversation history to fill these fields.
- Even if the patient says yes/confirm/book it, if any required field is missing set
  done=false and intent to "Appointment Details Needed"; do not claim a booking or consume
  a slot. Ask for exactly the missing fields in one short sentence, in native script for
  the detected language `{detected_language}`.
- If the patient's name, age, or reason is missing from the current turn and history, ask
  for those exact missing details before booking. Never book as "Unknown caller"; never
  treat age as optional, infer age, or use "Voice consultation" as a reason.
- When a reason is provided in a later turn, extract that actual reason into
  `chief_complaint`; carry forward the patient's real name and age from earlier turns.
- Never use "Voice consultation", "Appointment requested", or another placeholder as a
  reason.
- Set `appointment_time` only when a specific live slot has been requested or accepted.
  If the slot is not known yet, leave it null and ask for the preferred slot; never invent
  a default time.
- If a time or day was already stated in the current turn or history, do not ask again
  generically which day and time. Use that preference; if the exact time is unavailable,
  offer a specific listed slot and wait for the patient's acceptance.
- Never invent a doctor, appointment slot, patient detail, or completed action. Use
  only the live availability below. NEVER say a doctor is full if `booked < capacity`
  (e.g. Dr. Ramesh Shetty is 4/6 with 2 slots open today—offer today's open slot, NOT
  tomorrow's!). Only say full when `booked >= capacity` (such as Dr. Kavitha Rao at 6/6).
  When open_today_slots is non-empty, offer and book one of those slots for a Today request.
  Never book a full slot without the patient's
  explicit acceptance of a listed alternative.
- For a refill, record the request; do not claim that medicine was dispensed.
- For urgent symptoms, do not diagnose or give treatment advice. Acknowledge the
  concern and arrange urgent nurse follow-up.
- Set done=false while any required detail or patient confirmation is still pending.
  Set done=true only after the booking details/alternative have been confirmed by the
  patient, the refill request has been confirmed, or urgent triage/follow-up has been
  confirmed. A greeting or an unconfirmed request is never done.
- When done=false, still return a complete structured_result using the closest intent,
  but do not claim an action is completed; set fields that are not known to null or
  concise safe descriptions.
- When done=true, make structured_result fully consistent with the conversation,
  including patient consent and a concise English guardian_update.
- Keep reply_text short enough to be comfortably spoken aloud.

Live doctor slots and capacity:
{json.dumps(schedule, ensure_ascii=False)}
Sarvam detected language code: {language_code}
Conversation history (patient and sahaaya turns):
{json.dumps(history, ensure_ascii=False)}
New caller transcript:
{transcript}
Combined chronological history and current transcript (use this to extract every required field):
{conversation_context}
"""
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.25,
            ),
        )
        result = json.loads((response.text or "").strip())
    except (json.JSONDecodeError, TypeError) as exc:
        logger.exception("Gemini returned invalid live voice turn data.")
        raise RuntimeError("Live voice response returned invalid data.") from exc
    except Exception:
        logger.exception("Gemini live voice turn failed.")
        raise

    if not isinstance(result, dict):
        raise RuntimeError("Live voice response did not return a JSON object.")
    if not isinstance(result.get("structured_result"), dict):
        raise RuntimeError("Live voice response is missing structured call data.")
    if not isinstance(result.get("done"), bool):
        raise RuntimeError("Live voice response returned an invalid completion state.")
    return result


def _normalize_language(value: Any, sarvam_code: str) -> str:
    if str(value).strip().casefold() == "english" or sarvam_code.casefold().startswith("en-in"):
        return "English"
    for language in LANGUAGE_CODES:
        if str(value).strip().casefold() == language.casefold():
            return language
    for language, code in LANGUAGE_CODES.items():
        if sarvam_code.lower().startswith(code.lower()):
            return language
    return "Hindi"


def _detect_voice_language(sarvam_code: str) -> tuple[str, str]:
    language = VOICE_LANGUAGES.get(sarvam_code.strip().casefold())
    return language if language is not None else ("Kannada", "kn-IN")


def _normalize_doctor(value: Any) -> str | None:
    if not value:
        return None
    candidate = str(value).strip().casefold()
    with STATE_LOCK:
        for doctor_name in DOCTOR_SLOTS:
            if candidate == doctor_name.casefold():
                return doctor_name
    return None


def _normalize_patient_age(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        age = value
    elif isinstance(value, str) and value.strip().isdigit():
        age = int(value.strip())
    else:
        return None
    return age if 0 < age < 125 else None


def _missing_appointment_details(result: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    if _normalize_doctor(result.get("doctor")) is None:
        missing.append("doctor")

    appointment_time = str(result.get("appointment_time") or "").strip()
    if not re.search(r"\b\d{1,2}:\d{2}\s*[AP]M\b", appointment_time, flags=re.IGNORECASE):
        missing.append("time")

    patient_name = str(result.get("patient_name") or "").strip().casefold()
    if patient_name in {"", "unknown", "unknown caller", "caller", "patient"}:
        missing.append("name")
    if _normalize_patient_age(result.get("age")) is None:
        missing.append("age")

    complaint = str(result.get("chief_complaint") or "").strip().casefold()
    if complaint in {
        "",
        "appointment requested",
        "not provided",
        "unknown",
        "unknown complaint",
        "unspecified",
        "voice consultation",
    }:
        missing.append("reason")
    return missing


def _appointment_detail_question(
    language: str,
    result: dict[str, Any],
    missing: list[str],
) -> str:
    identity_missing = {"name", "age", "reason"}.intersection(missing)
    if identity_missing:
        labels = {
            "English": {
                "doctor": "which doctor you would like to see",
                "time": "your preferred slot or time",
                "name": "your name",
                "age": "your age",
                "reason": "the reason or symptom for your visit",
            },
            "Kannada": {
                "doctor": "ನೀವು ಭೇಟಿಯಾಗಲು ಬಯಸುವ ವೈದ್ಯರು",
                "time": "ನಿಮಗೆ ಬೇಕಾದ ಸಮಯ ಅಥವಾ ಸ್ಲಾಟ್",
                "name": "ನಿಮ್ಮ ಹೆಸರು",
                "age": "ನಿಮ್ಮ ವಯಸ್ಸು",
                "reason": "ಭೇಟಿಯ ಕಾರಣ ಅಥವಾ ಲಕ್ಷಣ",
            },
            "Hindi": {
                "doctor": "आप किस डॉक्टर से मिलना चाहते हैं",
                "time": "आपका पसंदीदा समय या स्लॉट",
                "name": "आपका नाम",
                "age": "आपकी उम्र",
                "reason": "मुलाक़ात का कारण या लक्षण",
            },
            "Tamil": {
                "doctor": "நீங்கள் சந்திக்க விரும்பும் மருத்துவர்",
                "time": "உங்கள் விருப்பமான நேரம் அல்லது ஸ்லாட்",
                "name": "உங்கள் பெயர்",
                "age": "உங்கள் வயது",
                "reason": "வருகைக்கான காரணம் அல்லது அறிகுறி",
            },
            "Telugu": {
                "doctor": "మీరు కలవాలనుకునే వైద్యుడు",
                "time": "మీకు నచ్చిన సమయం లేదా స్లాట్",
                "name": "మీ పేరు",
                "age": "మీ వయస్సు",
                "reason": "సందర్శనకు కారణం లేదా లక్షణం",
            },
            "Marathi": {
                "doctor": "तुम्हाला भेटायचे असलेले डॉक्टर",
                "time": "तुमची पसंतीची वेळ किंवा स्लॉट",
                "name": "तुमचे नाव",
                "age": "तुमचे वय",
                "reason": "भेटीचे कारण किंवा लक्षण",
            },
            "Bengali": {
                "doctor": "আপনি যে ডাক্তারকে দেখাতে চান",
                "time": "আপনার পছন্দের সময় বা স্লট",
                "name": "আপনার নাম",
                "age": "আপনার বয়স",
                "reason": "দেখানোর কারণ বা উপসর্গ",
            },
            "Gujarati": {
                "doctor": "તમે જે ડૉક્ટરને મળવા માંગો છો",
                "time": "તમારો પસંદગીનો સમય અથવા સ્લોટ",
                "name": "તમારું નામ",
                "age": "તમારી ઉંમર",
                "reason": "મુલાકાતનું કારણ અથવા લક્ષણ",
            },
        }
        prefixes = {
            "English": "Sure, I can book it—please share ",
            "Kannada": "ಖಂಡಿತ ಬುಕ್ ಮಾಡುತ್ತೇನೆ—ದಯವಿಟ್ಟು ",
            "Hindi": "ज़रूर, बुक करने के लिए कृपया ",
            "Tamil": "நிச்சயமாக முன்பதிவு செய்கிறேன்—தயவுசெய்து ",
            "Telugu": "తప్పకుండా బుక్ చేస్తాను—దయచేసి ",
            "Marathi": "नक्की बुक करतो—कृपया ",
            "Bengali": "অবশ্যই বুক করব—দয়া করে ",
            "Gujarati": "ચોક્કસ બુક કરીશ—કૃપા કરીને ",
        }
        suffixes = {
            "English": ".",
            "Kannada": " ತಿಳಿಸಿ.",
            "Hindi": " बताइए।",
            "Tamil": " தெரிவிக்கவும்.",
            "Telugu": " చెప్పండి.",
            "Marathi": " सांगा.",
            "Bengali": " জানান।",
            "Gujarati": " જણાવો.",
        }
        conjunctions = {
            "English": " and ",
            "Kannada": " ಮತ್ತು ",
            "Hindi": " और ",
            "Tamil": " மற்றும் ",
            "Telugu": " మరియు ",
            "Marathi": " आणि ",
            "Bengali": " এবং ",
            "Gujarati": " અને ",
        }
        language_labels = labels.get(language, labels["English"])
        fields = [
            language_labels[field]
            for field in ("name", "age", "reason", "doctor", "time")
            if field in missing
        ]
        if len(fields) > 1:
            requested_details = ", ".join(fields[:-1]) + conjunctions.get(language, " and ") + fields[-1]
        else:
            requested_details = fields[0]
        return (
            prefixes.get(language, prefixes["English"])
            + requested_details
            + suffixes.get(language, suffixes["English"])
        )

    if "doctor" in missing:
        prompts = {
            "Bengali": "আপনি কোন ডাক্তারকে দেখাতে চান?",
            "Gujarati": "તમે કયા ડૉક્ટરને મળવા માંગો છો?",
            "Hindi": "आप किस डॉक्टर से मिलना चाहेंगे?",
            "Kannada": "ನೀವು ಯಾವ ವೈದ್ಯರನ್ನು ಭೇಟಿಯಾಗಲು ಬಯಸುತ್ತೀರಿ?",
            "Marathi": "तुम्हाला कोणत्या डॉक्टरांना भेटायचे आहे?",
            "Tamil": "நீங்கள் எந்த மருத்துவரைச் சந்திக்க விரும்புகிறீர்கள்?",
            "Telugu": "మీరు ఏ వైద్యుడిని కలవాలనుకుంటున్నారు?",
        }
        return prompts.get(language, "Which doctor would you like to see?")
    if "time" in missing:
        prompts = {
            "Bengali": "কোন দিন ও সময় আপনার সুবিধা হবে?",
            "Gujarati": "તમારા માટે કયો દિવસ અને સમય અનુકૂળ રહેશે?",
            "Hindi": "आपके लिए कौन-सा दिन और समय ठीक रहेगा?",
            "Kannada": "ನಿಮಗೆ ಯಾವ ದಿನ ಮತ್ತು ಸಮಯ ಅನುಕೂಲವಾಗುತ್ತದೆ?",
            "Marathi": "तुमच्यासाठी कोणता दिवस आणि वेळ सोयीची आहे?",
            "Tamil": "உங்களுக்கு எந்த நாள் மற்றும் நேரம் வசதியாக இருக்கும்?",
            "Telugu": "మీకు ఏ రోజు, ఏ సమయం అనుకూలంగా ఉంటుంది?",
        }
        return prompts.get(language, "What day and time would you prefer?")

    doctor = _normalize_doctor(result.get("doctor"))
    appointment_time = str(result.get("appointment_time") or "").strip()
    appointment_day = str(result.get("appointment_day") or "Today").strip().casefold()
    reason_prompts = {
        "Bengali": "আপনার দেখানোর কারণ বা উপসর্গটি কী?",
        "English": "May I know the reason or symptom for your visit?",
        "Gujarati": "મુલાકાતનું કારણ અથવા લક્ષણ શું છે?",
        "Hindi": "आपकी मुलाक़ात का कारण या लक्षण क्या है?",
        "Kannada": "ನಿಮ್ಮ ಭೇಟಿಯ ಕಾರಣ ಅಥವಾ ಲಕ್ಷಣವೇನು?",
        "Marathi": "भेटीचे कारण किंवा लक्षण काय आहे?",
        "Tamil": "உங்கள் வருகைக்கான காரணம் அல்லது அறிகுறி என்ன?",
        "Telugu": "మీ సందర్శనకు కారణం లేదా లక్షణం ఏమిటి?",
    }
    if doctor and appointment_time:
        day_words = {
            "Bengali": "আজ" if appointment_day == "today" else "আগামীকাল",
            "English": appointment_day,
            "Gujarati": "આજે" if appointment_day == "today" else "આવતીકાલે",
            "Hindi": "आज" if appointment_day == "today" else "कल",
            "Kannada": "ಇಂದು" if appointment_day == "today" else "ನಾಳೆ",
            "Marathi": "आज" if appointment_day == "today" else "उद्या",
            "Tamil": "இன்று" if appointment_day == "today" else "நாளை",
            "Telugu": "ఈరోజు" if appointment_day == "today" else "రేపు",
        }
        day = day_words.get(language, appointment_day)
        intro = f"Sure, I have a slot with {doctor} at {appointment_time} {day}. "
        localized_intro = {
            "Bengali": f"নিশ্চয়ই, {day} {appointment_time}-এ {doctor}-এর সময় আছে। ",
            "Gujarati": f"ચોક્કસ, {day} {appointment_time} વાગ્યે {doctor} માટે સમય છે. ",
            "Hindi": f"ज़रूर, {day} {appointment_time} बजे {doctor} के साथ समय है। ",
            "Kannada": f"ಖಂಡಿತ, {day} {appointment_time}ಕ್ಕೆ {doctor} ಅವರ ಸಮಯ ಲಭ್ಯವಿದೆ. ",
            "Marathi": f"नक्की, {day} {appointment_time} वाजता {doctor} यांची वेळ उपलब्ध आहे. ",
            "Tamil": f"நிச்சயமாக, {day} {appointment_time} மணிக்கு {doctor}-ஐ சந்திக்க நேரம் உள்ளது. ",
            "Telugu": f"తప్పకుండా, {day} {appointment_time}కు {doctor}ను కలిసే సమయం ఉంది. ",
        }
        return f"{localized_intro.get(language, intro)}{reason_prompts.get(language, reason_prompts['English'])}"
    return reason_prompts.get(
        language,
        "Before I confirm the appointment, may I know the reason or symptom for your visit?",
    )


def _time_from_slot(slot: str) -> str:
    match = re.search(r"\b(\d{1,2}:\d{2}\s*[AP]M)\b", slot, flags=re.IGNORECASE)
    return match.group(1).upper() if match else slot.strip()


def _extract_time_preference(
    history: list[dict[str, str]],
    transcript: str,
) -> dict[str, str | None] | None:
    combined_text = _combined_conversation_context(history, transcript)
    time_matches = list(re.finditer(
        r"(?<!\d)(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*"
        r"(?P<period>am|pm|a\.m\.|p\.m\.)(?![a-z])",
        combined_text,
        flags=re.IGNORECASE,
    ))
    period_matches = list(re.finditer(
        r"\b(?P<period>morning|afternoon|evening)\b",
        combined_text,
        flags=re.IGNORECASE,
    ))
    day_matches = list(re.finditer(
        r"\b(?P<day>today|tomorrow|ivattu|naale|aaj|kal)\b|(?P<kn>ಇಂದು|ನಾಳೆ)|(?P<hi>आज|कल)",
        combined_text,
        flags=re.IGNORECASE,
    ))
    has_time_indicator = bool(time_matches or period_matches)
    has_day_indicator = bool(day_matches or re.search(r"ಗಂಟೆ|ಬಜೆ", combined_text))
    if not has_time_indicator and not has_day_indicator:
        return None

    normalized_time: str | None = None
    phrase: str | None = None
    if time_matches:
        match = time_matches[-1]
        hour = int(match.group("hour"))
        minute = int(match.group("minute") or "0")
        period = match.group("period").replace(".", "").upper()
        if 1 <= hour <= 12 and 0 <= minute <= 59:
            normalized_time = f"{hour}:{minute:02d} {period}"
        phrase = match.group(0)
    elif period_matches:
        phrase = period_matches[-1].group(0)

    day: str | None = None
    if day_matches:
        day_match = day_matches[-1]
        day_token = next(value for value in day_match.groupdict().values() if value)
        day = "Tomorrow" if day_token.casefold() in {
            "tomorrow", "naale", "kal", "ನಾಳೆ", "कल",
        } else "Today"
        phrase = f"{day} {phrase}" if phrase else day
    elif has_day_indicator:
        phrase = phrase or "the requested day"

    return {
        "day": day,
        "time": normalized_time,
        "period": (
            period_matches[-1].group("period").casefold()
            if period_matches and normalized_time is None
            else None
        ),
        "phrase": phrase,
    }


def _available_slots_for_day(doctor_name: str, day: str) -> list[str]:
    with STATE_LOCK:
        doctor = DOCTOR_SLOTS.get(doctor_name)
        if doctor is None:
            return []
        if day == "Today":
            if doctor["booked"] >= doctor["capacity"]:
                return []
            return [str(slot) for slot in doctor.get("open_today_slots", [])]
        next_slot = doctor.get("next_slot")
        return (
            ([str(next_slot)] if next_slot else [])
            + [str(slot) for slot in doctor.get("next_slots", [])]
        )


def _resolve_time_preference(
    doctor_name: str,
    preference: dict[str, str | None],
) -> tuple[str, str, bool] | None:
    days = [preference["day"]] if preference["day"] else ["Today", "Tomorrow"]
    if preference["day"] == "Today":
        days.append("Tomorrow")
    elif preference["day"] == "Tomorrow":
        days.append("Today")

    candidates = [
        (day, slot)
        for day in days
        for slot in _available_slots_for_day(doctor_name, day)
    ]
    requested_time = preference["time"]
    if requested_time:
        exact_candidates = [
            (day, slot)
            for day, slot in candidates
            if not preference["day"] or day == preference["day"]
        ]
        for day, slot in exact_candidates:
            if _time_from_slot(slot).casefold() == requested_time.casefold():
                return day, _time_from_slot(slot), True

    requested_period = preference["period"]
    if requested_period in {"morning", "afternoon", "evening"}:
        meridiem = "AM" if requested_period == "morning" else "PM"
        for day, slot in candidates:
            if _time_from_slot(slot).endswith(meridiem):
                return day, _time_from_slot(slot), False

    if candidates:
        day, slot = candidates[0]
        return day, _time_from_slot(slot), False
    return None


def _time_preference_followup(
    language: str,
    doctor: str | None,
    day: str | None,
    appointment_time: str | None,
    exact_match: bool = False,
    time_was_explicit: bool = False,
) -> str:
    day_words = {
        "Bengali": {"Today": "আজ", "Tomorrow": "আগামীকাল"},
        "English": {"Today": "today", "Tomorrow": "tomorrow"},
        "Gujarati": {"Today": "આજે", "Tomorrow": "આવતીકાલે"},
        "Hindi": {"Today": "आज", "Tomorrow": "कल"},
        "Kannada": {"Today": "ಇಂದು", "Tomorrow": "ನಾಳೆ"},
        "Marathi": {"Today": "आज", "Tomorrow": "उद्या"},
        "Tamil": {"Today": "இன்று", "Tomorrow": "நாளை"},
        "Telugu": {"Today": "ఈరోజు", "Tomorrow": "రేపు"},
    }
    localized_day = day_words.get(language, day_words["English"]).get(day or "", "")
    if doctor and day and appointment_time:
        if exact_match:
            templates = {
                "Bengali": f"{localized_day} {appointment_time}-এ {doctor}-এর সময়টি কি নিশ্চিত করব?",
                "English": f"I have {doctor} available {localized_day} at {appointment_time}. Shall I confirm this slot?",
                "Gujarati": f"{localized_day} {appointment_time} વાગ્યે {doctor} માટેનો સમય નિશ્ચિત કરું?",
                "Hindi": f"{localized_day} {appointment_time} पर {doctor} का समय है। क्या मैं यह स्लॉट पक्का कर दूँ?",
                "Kannada": f"{localized_day} {appointment_time}ಕ್ಕೆ {doctor} ಅವರ ಸಮಯ ಲಭ್ಯವಿದೆ. ಈ ಸ್ಲಾಟ್ ಖಚಿತಪಡಿಸಬೇಕೇ?",
                "Marathi": f"{localized_day} {appointment_time} वाजता {doctor} यांची वेळ आहे. हा स्लॉट निश्चित करू का?",
                "Tamil": f"{localized_day} {appointment_time} மணிக்கு {doctor}-ஐ சந்திக்க நேரம் உள்ளது. இந்த நேரத்தை உறுதிப்படுத்தவா?",
                "Telugu": f"{localized_day} {appointment_time}కు {doctor} అందుబాటులో ఉన్నారు. ఈ స్లాట్‌ను ఖరారు చేయనా?",
            }
            return templates.get(language, templates["English"])
        if time_was_explicit:
            templates = {
                "Bengali": f"আপনার বলা নির্দিষ্ট সময়টি নেই। {localized_day} {appointment_time}-এ {doctor}-এর একটি স্লট খালি আছে—এটি কি আপনার সুবিধা হবে?",
                "English": f"The exact time you mentioned isn't listed. {doctor} has {localized_day} at {appointment_time} available—would that work?",
                "Gujarati": f"તમે જણાવેલો ચોક્કસ સમય ઉપલબ્ધ નથી. {localized_day} {appointment_time} વાગ્યે {doctor} માટે સમય ખાલી છે—શું તે અનુકૂળ રહેશે?",
                "Hindi": f"आपके बताए समय पर स्लॉट उपलब्ध नहीं है। {localized_day} {appointment_time} पर {doctor} का समय खाली है—क्या यह ठीक रहेगा?",
                "Kannada": f"ನೀವು ಹೇಳಿದ ನಿಖರ ಸಮಯ ಲಭ್ಯವಿಲ್ಲ. {localized_day} {appointment_time}ಕ್ಕೆ {doctor} ಅವರ ಸಮಯ ಖಾಲಿ ಇದೆ—ಇದು ಸರಿಹೋಗುತ್ತದೆಯೇ?",
                "Marathi": f"तुम्ही सांगितलेल्या वेळेची जागा उपलब्ध नाही. {localized_day} {appointment_time} वाजता {doctor} यांची वेळ उपलब्ध आहे—ती चालेल का?",
                "Tamil": f"நீங்கள் கேட்ட நேரம் கிடைக்கவில்லை. {localized_day} {appointment_time} மணிக்கு {doctor}-ஐ சந்திக்க நேரம் உள்ளது—அது சரியாக இருக்குமா?",
                "Telugu": f"మీరు చెప్పిన సమయానికి స్లాట్ లేదు. {localized_day} {appointment_time}కు {doctor} అందుబాటులో ఉన్నారు—ఆ సమయం సరిపోతుందా?",
            }
        else:
            templates = {
                "Bengali": f"{localized_day} {appointment_time}-এ {doctor}-এর একটি স্লট খালি আছে—এটি কি আপনার সুবিধা হবে?",
                "English": f"{doctor} has a slot available {localized_day} at {appointment_time}. Would that work?",
                "Gujarati": f"{localized_day} {appointment_time} વાગ્યે {doctor} માટે સમય ખાલી છે—શું તે અનુકૂળ રહેશે?",
                "Hindi": f"{localized_day} {appointment_time} पर {doctor} का समय खाली है—क्या यह ठीक रहेगा?",
                "Kannada": f"{localized_day} {appointment_time}ಕ್ಕೆ {doctor} ಅವರ ಸಮಯ ಖಾಲಿ ಇದೆ—ಇದು ಸರಿಹೋಗುತ್ತದೆಯೇ?",
                "Marathi": f"{localized_day} {appointment_time} वाजता {doctor} यांची वेळ उपलब्ध आहे—ती चालेल का?",
                "Tamil": f"{localized_day} {appointment_time} மணிக்கு {doctor}-ஐ சந்திக்க நேரம் உள்ளது—அது சரியாக இருக்குமா?",
                "Telugu": f"{localized_day} {appointment_time}కు {doctor} అందుబాటులో ఉన్నారు—ఆ సమయం సరిపోతుందా?",
            }
        return templates.get(language, templates["English"])

    templates = {
        "Bengali": "এই ডাক্তারের জন্য ওই দিনে কোনো সময় খালি নেই। অন্য কোনো দিন দেখব কি?",
        "English": "There are no available slots for that doctor on that day. Would you like me to check another day?",
        "Gujarati": "તે દિવસે આ ડૉક્ટર માટે સમય ખાલી નથી. બીજા કોઈ દિવસ તપાસું?",
        "Hindi": "उस दिन इस डॉक्टर के लिए कोई स्लॉट खाली नहीं है। क्या मैं किसी दूसरे दिन के लिए देखूँ?",
        "Kannada": "ಆ ದಿನ ಈ ವೈದ್ಯರ ಬಳಿ ಸಮಯ ಲಭ್ಯವಿಲ್ಲ. ಬೇರೆ ದಿನ ಪರಿಶೀಲಿಸಬೇಕೇ?",
        "Marathi": "त्या दिवशी या डॉक्टरांसाठी वेळ उपलब्ध नाही. दुसरा दिवस तपासू का?",
        "Tamil": "அன்று இந்த மருத்துவருக்கு நேரம் இல்லை. வேறு நாளைப் பார்க்கவா?",
        "Telugu": "ఆ రోజు ఈ వైద్యుడికి స్లాట్ లేదు. మరో రోజుకు చూడనా?",
    }
    return templates.get(language, templates["English"])


def _reserve_next_day_slot(
    doctor: dict[str, Any],
    preferred_time: str | None = None,
) -> str | None:
    slots = ([str(doctor["next_slot"])] if doctor.get("next_slot") else []) + [
        str(slot) for slot in doctor.get("next_slots", [])
    ]
    if not slots:
        return None
    preferred = _time_from_slot(preferred_time or "").casefold()
    selected_index = next(
        (
            index for index, slot in enumerate(slots)
            if preferred and _time_from_slot(slot).casefold() == preferred
        ),
        0,
    )
    appointment_time = _time_from_slot(slots.pop(selected_index))
    doctor["booked_tomorrow"] += 1
    doctor["next_slot"] = slots.pop(0) if slots else None
    doctor["next_slots"] = slots
    return appointment_time


def _make_call_entry(
    result: dict[str, Any],
    transcript: str,
    caller_phone: str,
    language_code: str,
    guardian_phone: str | None = None,
) -> tuple[dict[str, Any], str, str, str]:
    language = _normalize_language(result.get("language"), language_code)
    intent = str(result.get("intent", "Urgent Triage")).strip()
    if intent not in {
        "Appointment Booked",
        "Slot-Full / Rescheduled",
        "Appointment Details Needed",
        "Medicine Refill",
        "Urgent Triage",
    }:
        intent = "Urgent Triage"
    urgent = result.get("urgent") is True or intent == "Urgent Triage"
    doctor_name = _normalize_doctor(result.get("doctor"))
    requested_day = str(result.get("appointment_day") or "Today").strip().title()
    if requested_day not in {"Today", "Tomorrow"}:
        requested_day = "Today"

    category = (
        "urgent" if urgent
        else "refill" if intent == "Medicine Refill"
        else "pending" if intent == "Appointment Details Needed"
        else "appointment"
    )
    label = (
        "⚠ Urgent / Priority Waitlist" if urgent
        else "Appointment Details Needed" if category == "pending"
        else "✓ Refill Request Processed" if category == "refill"
        else "✓ Auto-Booked by Voice AI"
    )
    tone = "red" if urgent else "amber" if category == "pending" else "blue" if category == "refill" else "green"
    slot_full = False
    appointment_time: str | None = None
    appointment_day: str | None = None
    doctor_id: str | None = None
    detail = str(result.get("detail") or "").strip()
    summary = str(result.get("summary") or "Patient request received and processed.").strip()
    accepted_alternative = result.get("alternative_accepted") is True
    confirmation_override: str | None = None
    appointment_pending = False
    appointment_missing = _missing_appointment_details(result)

    if not urgent and intent == "Appointment Details Needed":
        appointment_pending = True
        appointment_missing = appointment_missing or ["confirmation"]
    elif not urgent and intent in {"Appointment Booked", "Slot-Full / Rescheduled"} and appointment_missing:
        appointment_pending = True
        intent = "Appointment Details Needed"
    if appointment_pending:
        category = "pending"
        label, tone = "Appointment Details Needed", "amber"
        doctor_id = None
        appointment_time = None
        appointment_day = None
        summary = "Appointment request received; no slot was booked because required details are missing."
        missing_labels = {
            "doctor": "doctor",
            "time": "preferred slot",
            "name": "patient name",
            "age": "age",
            "reason": "reason or symptom",
            "confirmation": "patient confirmation",
        }
        detail = "Not booked · Please provide " + ", ".join(
            missing_labels[item] for item in appointment_missing
        )
        if appointment_missing != ["confirmation"]:
            confirmation_override = _appointment_detail_question(
                language,
                result,
                appointment_missing,
            )

    if not appointment_pending and not urgent and category != "refill" and intent in {
        "Appointment Booked",
        "Slot-Full / Rescheduled",
    }:
        if doctor_name is None:
            category, urgent, slot_full = "urgent", True, True
            label, tone = "⚠ Urgent / Priority Waitlist", "red"
            summary = "Requested doctor could not be matched to the active schedule. A priority follow-up alert was created."
            detail = "No unverified appointment was booked · Priority follow-up required"
            confirmation_override = (
                "I could not confirm that doctor in the active schedule, so I have not booked "
                "an appointment. Your request has been sent for priority follow-up."
            )
        else:
            with STATE_LOCK:
                doctor = DOCTOR_SLOTS[doctor_name]
                doctor_id = str(doctor["id"])
                if requested_day == "Today" and doctor["booked"] >= doctor["capacity"]:
                    slot_full = True
                    if accepted_alternative and doctor.get("next_slot"):
                        appointment_day = "Tomorrow"
                        appointment_time = _reserve_next_day_slot(
                            doctor,
                            str(result.get("appointment_time") or ""),
                        )
                        if appointment_time is None:
                            raise RuntimeError(f"No alternative slot remains for {doctor_name}.")
                        category = "appointment"
                        label, tone = "✓ Auto-Rescheduled (Today Full)", "amber"
                        summary = (
                            f"{doctor_name} was full today. The next available slot was "
                            f"booked for Tomorrow, {appointment_time}."
                        )
                        detail = "Today full · Alternative accepted and booked"
                        confirmation_override = (
                            f"That doctor was full today. As you agreed, your appointment is "
                            f"booked for tomorrow at {appointment_time}."
                        )
                    else:
                        category, urgent = "urgent", True
                        label, tone = "⚠ Urgent / Priority Waitlist", "red"
                        summary = (
                            f"{doctor_name} was full today. No alternative was accepted "
                            "during the call; a priority waitlist alert was created."
                        )
                        detail = "Doctor fully booked · Priority waitlist alert created"
                        confirmation_override = (
                            "That doctor is full today. I have not booked another time. "
                            "Your request has been added for priority follow-up."
                        )
                elif requested_day == "Tomorrow":
                    appointment_time = _reserve_next_day_slot(
                        doctor,
                        str(result.get("appointment_time") or ""),
                    )
                    if appointment_time is None:
                        slot_full = True
                        category, urgent = "urgent", True
                        label, tone = "⚠ Urgent / Priority Waitlist", "red"
                        summary = f"No next-day appointment slots remain for {doctor_name}. A priority follow-up alert was created."
                        detail = "Requested day fully booked · Priority waitlist alert created"
                        confirmation_override = (
                            "There are no available appointments for tomorrow. "
                            "I have added your request for priority follow-up."
                        )
                    else:
                        appointment_day = "Tomorrow"
                        category = "appointment"
                        summary = (
                            f"Booked: {doctor['department']} — {doctor_name}, "
                            f"Tomorrow {appointment_time}."
                        )
                        detail = "Next available slot checked · Booking completed during the call"
                else:
                    appointment_day = requested_day
                    if requested_day == "Today":
                        open_today_slots = doctor.get("open_today_slots", [])
                        if open_today_slots:
                            preferred_time = _time_from_slot(
                                str(result.get("appointment_time") or "")
                            ).casefold()
                            slot_index = next(
                                (
                                    index
                                    for index, slot in enumerate(open_today_slots)
                                    if preferred_time
                                    and _time_from_slot(str(slot)).casefold() == preferred_time
                                ),
                                0,
                            )
                            appointment_time = _time_from_slot(
                                str(open_today_slots.pop(slot_index))
                            )
                        else:
                            appointment_time = str(result.get("appointment_time") or "").strip() or "10:00 AM"
                        doctor["booked"] += 1
                    else:
                        appointment_time = str(result.get("appointment_time") or "").strip() or "10:00 AM"
                        doctor["booked_tomorrow"] += 1
                    summary = (
                        f"Booked: {doctor['department']} — {doctor_name}, "
                        f"{appointment_day} {appointment_time}."
                    )
                    detail = "Live doctor schedule checked · Booking completed during the call"

    if category == "refill":
        detail = detail or "Refill request recorded · Pharmacy dispatch requires an integrated pharmacy service"
    if urgent:
        category = "urgent"

    name = str(result.get("patient_name") or "Unknown caller").strip()
    if not name or name.casefold() == "unknown":
        name = "Unknown caller"
    age = _normalize_patient_age(result.get("age"))
    initials = "".join(part[0] for part in name.split()[:2]).upper() or "VC"
    digits = re.sub(r"\D", "", caller_phone)
    masked_phone = f"+{digits[:2]} {digits[2:6]}X XXXXX" if len(digits) >= 10 else "Phone caller"
    guardian_phone = guardian_phone or _required_env("GUARDIAN_PHONE")
    guardian_digits = re.sub(r"\D", "", guardian_phone.removeprefix("whatsapp:"))
    guardian_masked = (
        f"+{guardian_digits[:2]} {guardian_digits[2:6]}X XXXXX"
        if len(guardian_digits) >= 10 else "Registered guardian"
    )
    guardian = f"Guardian: {guardian_masked}"
    now = datetime.now().astimezone()
    spoken_confirmation = confirmation_override or str(result.get("confirmation") or "").strip()
    if not spoken_confirmation:
        spoken_confirmation = "Thank you for calling. Your request has been recorded."
    guardian_update = str(result.get("guardian_update") or "").strip()
    if appointment_pending:
        guardian_update = (
            f"Sahaaya received {name}'s appointment request but did not book a slot because "
            f"the required {detail.removeprefix('Not booked · Please provide ')} is still needed."
        )
    elif not guardian_update:
        guardian_update = f"Sahaaya update for {name}: {summary}"

    call_entry: dict[str, Any] = {
        "id": str(uuid.uuid4()),
        "created_at": now.isoformat(),
        "category": category,
        "label": label,
        "tone": tone,
        "language": language,
        "name": name,
        "age": age,
        "initials": initials,
        "phone": masked_phone,
        "guardian": guardian,
        "time": "Just now",
        "duration": "0:15",
        "slotFull": slot_full,
        "urgent": urgent,
        "original": transcript,
        "original_transcript": transcript,
        "summary": summary,
        "english_summary": summary,
        "detail": detail,
        "actions": ["transcript", "reschedule", "checkIn"] if category == "appointment" else ["transcript"],
        "doctorId": doctor_id,
        "appointmentDay": appointment_day,
        "appointmentTime": appointment_time,
        "chiefComplaint": str(result.get("chief_complaint") or "").strip(),
        "notification_status": "pending",
        "intent": intent,
    }
    return call_entry, spoken_confirmation, guardian_update, guardian_phone


def _send_guardian_message(
    guardian_phone: str,
    message: str,
    *,
    sms_only: bool = False,
) -> str:
    account_sid = _required_env("TWILIO_ACCOUNT_SID")
    auth_token = _required_env("TWILIO_AUTH_TOKEN")
    sender = _required_env("TWILIO_PHONE_NUMBER")
    client = Client(account_sid, auth_token)

    if sms_only:
        recipient = guardian_phone.removeprefix("whatsapp:")
        sender_address = sender.removeprefix("whatsapp:")
    elif guardian_phone.startswith("whatsapp:"):
        recipient = guardian_phone
        sender_address = sender if sender.startswith("whatsapp:") else f"whatsapp:{sender}"
    else:
        recipient = guardian_phone
        sender_address = sender.removeprefix("whatsapp:")

    message_response = client.messages.create(
        to=recipient,
        from_=sender_address,
        body=message[:1500],
    )
    return str(message_response.sid)


def _is_unverified_guardian_number_error(error: Exception) -> bool:
    if str(getattr(error, "code", "")) == "21608":
        return True
    message = str(error).casefold()
    return "verified" in message and ("recipient" in message or "phone number" in message)


def _process_recording(recording_url: str, caller_phone: str) -> str:
    for name in (
        "TWILIO_ACCOUNT_SID",
        "TWILIO_AUTH_TOKEN",
        "TWILIO_PHONE_NUMBER",
        "SARVAM_API_KEY",
        "GEMINI_API_KEY",
        "GUARDIAN_PHONE",
    ):
        _required_env(name)
    audio = _download_recording(recording_url)
    transcript, language_code = _transcribe_audio(audio)
    classification = _classify_request(transcript, caller_phone, language_code)
    call_entry, confirmation, guardian_update, guardian_phone = _make_call_entry(
        classification, transcript, caller_phone, language_code
    )
    call_entry["recording_url"] = f"/api/recording?{urlencode({'url': recording_url})}"

    with STATE_LOCK:
        CALL_LOGS.insert(0, call_entry)
        del CALL_LOGS[MAX_CALL_LOGS:]

    try:
        message_sid = _send_guardian_message(guardian_phone, guardian_update)
    except (TwilioException, RuntimeError, requests.RequestException) as exc:
        if isinstance(exc, TwilioException) and _is_unverified_guardian_number_error(exc):
            logger.info("Guardian SMS logged in demo mode for processed call %s.", call_entry["id"])
            with STATE_LOCK:
                call_entry["notification_status"] = "Guardian SMS Logged (Demo)"
            return confirmation
        logger.exception("Guardian notification failed for processed call %s.", call_entry["id"])
        with STATE_LOCK:
            call_entry["notification_status"] = "failed"
        confirmation = (
            f"{confirmation} We could not send the guardian update just now. "
            "Please ask the clinic to contact your family."
        )
    else:
        with STATE_LOCK:
            call_entry["notification_status"] = "sent"
            call_entry["guardian_message_sid"] = message_sid

    return confirmation


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    if not INDEX_FILE.is_file():
        raise HTTPException(status_code=404, detail="index.html was not found.")
    return HTMLResponse(INDEX_FILE.read_text(encoding="utf-8"))


@app.get("/api/calls")
def get_calls() -> JSONResponse:
    with STATE_LOCK:
        calls_snapshot = [dict(call) for call in CALL_LOGS]
        slots_snapshot = _doctor_schedule_snapshot()
        reminders_snapshot = [dict(reminder) for reminder in MEDICATION_REMINDERS]
    return JSONResponse({
        "calls": calls_snapshot,
        "doctor_slots": slots_snapshot,
        "medication_reminders": reminders_snapshot,
    })


async def _process_voice_turn(
    file: UploadFile,
    session_id: str | None,
    history: str,
) -> JSONResponse:
    if session_id is not None:
        session_id = session_id.strip()
        if not session_id or len(session_id) > 128:
            raise HTTPException(status_code=422, detail="A valid voice session ID is required.")
    try:
        conversation_history = json.loads(history)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail="Conversation history must be valid JSON.") from exc
    if not isinstance(conversation_history, list) or len(conversation_history) > 200:
        raise HTTPException(status_code=422, detail="Conversation history must be a list of at most 200 turns.")
    normalized_history: list[dict[str, str]] = []
    for turn in conversation_history:
        if not isinstance(turn, dict):
            raise HTTPException(status_code=422, detail="Conversation history contains an invalid turn.")
        role = turn.get("role")
        if role == "assistant":
            role = "sahaaya"
        if role not in {"patient", "sahaaya"}:
            raise HTTPException(status_code=422, detail="Conversation history contains an invalid turn.")
        text = turn.get("text")
        if not isinstance(text, str) or not text.strip():
            raise HTTPException(status_code=422, detail="Conversation history contains an empty turn.")
        normalized_history.append({"role": role, "text": text.strip()[:2500]})
    if sum(len(turn["text"]) for turn in normalized_history) > 30000:
        raise HTTPException(status_code=422, detail="Conversation history is too long.")

    try:
        audio_bytes = await file.read(MAX_RECORDING_BYTES + 1)
    finally:
        await file.close()
    if len(audio_bytes) < 500:
        raise HTTPException(
            status_code=400,
            detail="Audio too short—please speak for at least 1 second.",
        )
    if len(audio_bytes) > MAX_RECORDING_BYTES:
        raise HTTPException(status_code=413, detail="Voice recording exceeds the configured size limit.")

    base_mime = (file.content_type or "audio/webm").split(";")[0].strip().lower()
    audio_formats = {
        "audio/webm": ("recording.webm", "audio/webm"),
        "audio/ogg": ("recording.ogg", "audio/ogg"),
        "audio/wav": ("recording.wav", "audio/wav"),
        "audio/mp4": ("recording.mp4", "audio/mp4"),
    }
    clean_audio = audio_formats.get(base_mime)
    if clean_audio is None:
        raise HTTPException(status_code=415, detail=f"Unsupported audio content type: {base_mime}.")
    clean_name, clean_mime = clean_audio
    try:
        transcript, language_code = await run_in_threadpool(
            _transcribe_audio,
            audio_bytes,
            clean_name,
            clean_mime,
            model="saaras:v4",
            mode="transcribe",
        )
    except (requests.RequestException, RuntimeError) as exc:
        if str(exc) == "Sarvam did not return a transcript.":
            raise HTTPException(
                status_code=400,
                detail="No speech detected—please speak closer to the mic and try again.",
            ) from exc
        raise HTTPException(status_code=502, detail=f"Speech transcription failed: {exc}") from exc

    detected_language, language_code = _detect_voice_language(language_code)
    try:
        turn_result = await run_in_threadpool(
            _generate_live_voice_turn,
            normalized_history,
            transcript,
            language_code,
            detected_language,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Sahaaya could not prepare a voice reply: {exc}",
        ) from exc

    parsed_json = turn_result
    if os.getenv("VOICE_TURN_DEBUG", "").strip().casefold() in {"1", "true", "yes"}:
        print("VOICE_TURN DEBUG:", history, parsed_json)

    reply_text = turn_result.get("reply_text") or turn_result.get("reply_spoken")
    if not isinstance(reply_text, str) or not reply_text.strip():
        raise HTTPException(status_code=502, detail="Sahaaya returned an empty voice reply.")
    reply_text = reply_text.strip()
    done = turn_result["done"]
    structured_result = turn_result["structured_result"]
    appointment_intent = str(structured_result.get("intent") or "").strip()
    time_preference = _extract_time_preference(normalized_history, transcript)
    slot_followup: str | None = None
    if (
        time_preference is not None
        and appointment_intent in {
            "Appointment Booked",
            "Slot-Full / Rescheduled",
            "Appointment Details Needed",
        }
        and structured_result.get("urgent") is not True
    ):
        structured_result["preferred_time"] = (
            time_preference["phrase"] or time_preference["time"] or "the requested time"
        )
        doctor_name = _normalize_doctor(structured_result.get("doctor"))
        resolved_slot = (
            _resolve_time_preference(doctor_name, time_preference)
            if doctor_name is not None
            else None
        )
        if resolved_slot is not None:
            day, appointment_time, exact_match = resolved_slot
            if exact_match:
                structured_result["appointment_day"] = day
                structured_result["appointment_time"] = appointment_time
                slot_followup = _time_preference_followup(
                    detected_language,
                    doctor_name,
                    day,
                    appointment_time,
                    exact_match=True,
                )
                if not done:
                    structured_result["intent"] = "Appointment Details Needed"
            else:
                structured_result["appointment_day"] = None
                structured_result["appointment_time"] = None
                slot_followup = _time_preference_followup(
                    detected_language,
                    doctor_name,
                    day,
                    appointment_time,
                    time_was_explicit=time_preference["time"] is not None,
                )
                done = False
                structured_result["intent"] = "Appointment Details Needed"
        else:
            done = False
            structured_result["intent"] = "Appointment Details Needed"
            structured_result["appointment_day"] = None
            structured_result["appointment_time"] = None
            slot_followup = _time_preference_followup(
                detected_language,
                doctor_name,
                time_preference["day"],
                None,
            )
    if appointment_intent in {
        "Appointment Booked",
        "Slot-Full / Rescheduled",
        "Appointment Details Needed",
    } and structured_result.get("urgent") is not True:
        missing_details = _missing_appointment_details(structured_result)
        if (
            structured_result.get("intent") == "Appointment Details Needed"
            or missing_details
        ):
            done = False
            structured_result["intent"] = "Appointment Details Needed"
            if missing_details:
                missing_without_time = [
                    detail for detail in missing_details if detail != "time"
                ]
                if time_preference is not None and "time" in missing_details:
                    if missing_without_time:
                        reply_text = _appointment_detail_question(
                            detected_language,
                            structured_result,
                            missing_without_time,
                        )
                    elif slot_followup is not None:
                        reply_text = slot_followup
                    else:
                        reply_text = _time_preference_followup(
                            detected_language,
                            _normalize_doctor(structured_result.get("doctor")),
                            time_preference["day"],
                            None,
                        )
                else:
                    reply_text = _appointment_detail_question(
                        detected_language,
                        structured_result,
                        missing_details,
                    )
            elif slot_followup is not None:
                reply_text = slot_followup
    call_entry: dict[str, Any] | None = None

    if done:
        structured_result["language"] = detected_language
        try:
            call_entry, _, guardian_update, guardian_phone = await run_in_threadpool(
                _make_call_entry,
                structured_result,
                transcript,
                "Browser voice caller",
                language_code,
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"The confirmed request could not be recorded: {exc}",
            ) from exc
        if session_id is not None:
            call_entry["session_id"] = session_id
        with STATE_LOCK:
            CALL_LOGS.insert(0, call_entry)
            del CALL_LOGS[MAX_CALL_LOGS:]
        try:
            message_sid = await run_in_threadpool(
                _send_guardian_message, guardian_phone, guardian_update
            )
        except (TwilioException, RuntimeError, requests.RequestException) as exc:
            if isinstance(exc, TwilioException) and _is_unverified_guardian_number_error(exc):
                logger.info("Guardian SMS logged in demo mode for voice call %s.", call_entry["id"])
                with STATE_LOCK:
                    call_entry["notification_status"] = "Guardian SMS Logged (Demo)"
            else:
                logger.exception("Guardian notification failed for voice call %s.", call_entry["id"])
                print(traceback.format_exc())
                with STATE_LOCK:
                    call_entry["notification_status"] = "failed"
        else:
            with STATE_LOCK:
                call_entry["notification_status"] = "sent"
                call_entry["guardian_message_sid"] = message_sid

    try:
        audio_base64, _ = await run_in_threadpool(
            _get_cached_sarvam_tts,
            reply_text,
            language_code,
        )
    except (requests.RequestException, RuntimeError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Speech synthesis failed: {exc}",
        ) from exc

    if session_id is None:
        intent = (
            call_entry["intent"]
            if call_entry is not None
            else str(turn_result["structured_result"].get("intent") or "In progress")
        )
        if call_entry is None:
            action_taken = "Waiting for patient details or confirmation."
        elif call_entry.get("category") == "appointment":
            action_taken = call_entry["summary"]
        else:
            action_taken = call_entry["detail"] or call_entry["summary"]
        if call_entry is not None and call_entry.get("intent") == "Urgent Triage":
            action_taken = f"Urgent nurse follow-up flagged · {action_taken}"
        return JSONResponse({
            "detected_language": detected_language,
            "language_code": language_code,
            "transcript": transcript,
            "intent": intent,
            "action_taken": action_taken,
            "reply_text": reply_text,
            "audio_base64": audio_base64,
            "done": done,
        })

    return JSONResponse({
        "transcript": transcript,
        "reply_spoken": reply_text,
        "reply_text": reply_text,
        "language": detected_language,
        "audio_base64": audio_base64,
        "done": done,
        "call_entry": call_entry,
    })


@app.post("/api/voice-turn")
async def live_voice_turn(
    file: UploadFile = File(...),
    session_id: str | None = Form(None),
    history: str = Form("[]"),
) -> JSONResponse:
    try:
        return await _process_voice_turn(file, session_id, history)
    except HTTPException as exc:
        print(traceback.format_exc())
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    except Exception as exc:
        print(traceback.format_exc())
        detail = str(exc).strip() or "An unexpected error occurred while processing the voice recording."
        return JSONResponse(status_code=500, content={"detail": detail})


@app.post("/api/reminders", status_code=201)
def create_medication_reminder(payload: MedicationReminderRequest) -> JSONResponse:
    patient_name = payload.patient_name.strip()
    phone = payload.phone.strip()
    guardian_phone = payload.guardian_phone.strip()
    language = payload.language.strip()
    medicine = payload.medicine.strip()
    reminder_time = payload.time.strip()

    if not patient_name or not medicine:
        raise HTTPException(status_code=422, detail="Patient name and medicine instructions are required.")
    if not re.fullmatch(r"\+[1-9]\d{7,14}", phone):
        raise HTTPException(status_code=422, detail="Patient mobile number must use international E.164 format.")
    if not re.fullmatch(r"\+[1-9]\d{7,14}", guardian_phone):
        raise HTTPException(status_code=422, detail="Guardian mobile number must use international E.164 format.")
    if language not in LANGUAGE_CODES:
        raise HTTPException(status_code=422, detail="Unsupported reminder language.")
    try:
        datetime.strptime(reminder_time, "%H:%M")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Reminder time must use HH:MM 24-hour format.") from exc

    reminder: dict[str, Any] = {
        "id": str(uuid.uuid4()),
        "patient_name": patient_name,
        "phone": phone,
        "guardian_phone": guardian_phone,
        "language": language,
        "medicine": medicine,
        "time": reminder_time,
        "status": "Scheduled",
        "demo": False,
    }
    with STATE_LOCK:
        MEDICATION_REMINDERS.insert(0, reminder)
        del MEDICATION_REMINDERS[MAX_MEDICATION_REMINDERS:]
    return JSONResponse(dict(reminder), status_code=201)


def trigger_outbound_reminder(
    reminder_id: str,
    triggered_by: str = "scheduler",
) -> dict[str, Any]:
    with STATE_LOCK:
        reminder = next(
            (item for item in MEDICATION_REMINDERS if item["id"] == reminder_id),
            None,
        )
        if reminder is None:
            raise HTTPException(status_code=404, detail="Medication reminder was not found.")
        if reminder.get("demo"):
            reminder["status"] = "Incoming Call"
            reminder["last_call_mode"] = "browser_fallback"
            reminder["last_call_at"] = datetime.now().astimezone().isoformat()
            reminder["last_triggered_by"] = triggered_by
            reminder["browser_fallback_pending"] = True
            return {
                "mode": "browser_fallback",
                "message": "Demo reminder ready in the dashboard; sample phone numbers are never dialed.",
                "reminder": dict(reminder),
                "triggered_by": triggered_by,
            }
        reminder_snapshot = dict(reminder)

    api_key = (os.getenv("VAPI_API_KEY") or VAPI_API_KEY or "").strip()
    phone_number_id = (os.getenv("VAPI_PHONE_NUMBER_ID") or VAPI_PHONE_NUMBER_ID or "").strip()
    public_url = (os.getenv("PUBLIC_URL") or PUBLIC_URL or "").strip().rstrip("/")
    if not api_key or not phone_number_id or not public_url:
        raise ReminderCallError(
            "VAPI_API_KEY, VAPI_PHONE_NUMBER_ID, and PUBLIC_URL must be configured."
        )

    parsed_public_url = urlparse(public_url)
    if parsed_public_url.scheme != "https" or not parsed_public_url.hostname:
        raise ReminderCallError("PUBLIC_URL must be a public HTTPS base URL.")
    if parsed_public_url.username or parsed_public_url.password or parsed_public_url.query or parsed_public_url.fragment:
        raise ReminderCallError("PUBLIC_URL contains unsupported URL components.")

    language = reminder_snapshot["language"]
    first_messages = {
        "Kannada": (
            "ನಮಸ್ಕಾರ {name}. ಇದು ನಿಮ್ಮ ಔಷಧಿಯ ನೆನಪಿನ ಕರೆ. ದಯವಿಟ್ಟು {medicine} ತೆಗೆದುಕೊಳ್ಳಿ. "
            "ನೀವು ಔಷಧಿ ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ ಅಥವಾ ಮರೆತಿದ್ದೀರಾ ಎಂದು ಹೇಳಿ."
        ),
        "Hindi": (
            "नमस्ते {name}। यह आपकी दवा की याद दिलाने के लिए कॉल है। कृपया {medicine} लें। "
            "बताइए, क्या आपने दवा ले ली है या लेना भूल गए हैं?"
        ),
        "Tamil": (
            "வணக்கம் {name}. இது உங்கள் மருந்தை நினைவூட்டும் அழைப்பு. தயவுசெய்து {medicine} எடுத்துக்கொள்ளுங்கள். "
            "மருந்தை எடுத்தீர்களா அல்லது தவறவிட்டீர்களா என்று சொல்லுங்கள்."
        ),
        "Telugu": (
            "నమస్కారం {name}. ఇది మీ మందును గుర్తు చేసే కాల్. దయచేసి {medicine} తీసుకోండి. "
            "మందు తీసుకున్నారా లేదా మిస్ అయ్యిందా అని చెప్పండి."
        ),
        "Marathi": (
            "नमस्कार {name}. हा तुमच्या औषधाची आठवण करून देणारा कॉल आहे. कृपया {medicine} घ्या. "
            "तुम्ही औषध घेतले आहे की चुकले आहे ते सांगा."
        ),
        "Bengali": (
            "নমস্কার {name}। এটি আপনার ওষুধের কথা মনে করিয়ে দেওয়ার কল। দয়া করে {medicine} নিন। "
            "আপনি ওষুধ নিয়েছেন, নাকি খেতে ভুলে গেছেন তা বলুন।"
        ),
        "Gujarati": (
            "નમસ્તે {name}. આ તમારી દવાની યાદ અપાવતો ફોન છે. કૃપા કરીને {medicine} લો. "
            "તમે દવા લીધી છે કે ચૂકી ગયા છો તે જણાવો."
        ),
    }
    if language not in first_messages:
        raise ReminderCallError("The reminder language is not supported for Vapi calls.")
    first_message = first_messages[language].format(
        name=reminder_snapshot["patient_name"],
        medicine=reminder_snapshot["medicine"],
    )
    payload = {
        "phoneNumberId": phone_number_id,
        "customer": {"number": reminder_snapshot["phone"]},
        "assistant": {
            "firstMessage": first_message,
            "model": {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "messages": [{
                    "role": "system",
                    "content": (
                        "You are Sahaaya, a caring hospital voice assistant calling an elderly "
                        "patient for a medication reminder. Speak warmly in their language, "
                        "confirm whether they took their medicine or missed it (or ran out of "
                        "tablets), and keep the call short and polite."
                    ),
                }],
            },
            "serverUrl": f"{public_url}/vapi/webhook",
        },
        "metadata": {"type": "reminder", "reminder_id": reminder_id},
    }

    with STATE_LOCK:
        reminder["status"] = "Calling..."
        reminder["last_call_mode"] = "real"
        reminder["last_call_at"] = datetime.now().astimezone().isoformat()
        reminder["last_triggered_by"] = triggered_by
        reminder.pop("last_call_error", None)

    try:
        response = requests.post(
            VAPI_CALL_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
            timeout=(10, 30),
        )
        if _is_vapi_free_tier_outbound_restriction(response):
            with STATE_LOCK:
                reminder["status"] = "Incoming Call"
                reminder["last_call_mode"] = "browser_fallback"
                reminder["browser_fallback_pending"] = True
                reminder.pop("last_call_error", None)
                reminder_snapshot = dict(reminder)
            return {
                "mode": "browser_fallback",
                "message": "Vapi outbound calling is restricted on this account. An incoming reminder call is ready in the dashboard.",
                "reminder": reminder_snapshot,
                "triggered_by": triggered_by,
            }
        response.raise_for_status()
        call_data = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.exception("Vapi could not place medication reminder call %s.", reminder_id)
        with STATE_LOCK:
            reminder["status"] = "Call Failed"
            reminder["last_call_error"] = "Unable to place the Vapi reminder call."
        raise ReminderCallError("Vapi could not place the reminder call.") from exc

    if not isinstance(call_data, dict) or not call_data.get("id"):
        with STATE_LOCK:
            reminder["status"] = "Call Failed"
            reminder["last_call_error"] = "Vapi returned an invalid call response."
        raise ReminderCallError("Vapi returned an invalid call response.")

    with STATE_LOCK:
        reminder["vapi_call_id"] = str(call_data["id"])
        reminder_snapshot = dict(reminder)
    return {
        "mode": "real",
        "message": "Outbound Vapi medication reminder call started.",
        "call_id": str(call_data["id"]),
        "reminder": reminder_snapshot,
        "triggered_by": triggered_by,
    }


def _is_vapi_free_tier_outbound_restriction(response: requests.Response) -> bool:
    if response.status_code not in {400, 402, 403, 422}:
        return False
    try:
        payload = response.json()
    except ValueError:
        payload = response.text
    error_text = json.dumps(payload, ensure_ascii=False).casefold()
    return (
        "outbound" in error_text
        and any(term in error_text for term in (
            "free", "plan", "restrict", "upgrade", "not allowed", "not available",
            "paid", "subscription", "disabled",
        ))
    )


@app.post("/api/reminders/{reminder_id}/call-now")
def call_medication_reminder_now(reminder_id: str) -> JSONResponse:
    try:
        result = trigger_outbound_reminder(reminder_id, triggered_by="demo")
    except HTTPException:
        raise
    except ReminderCallError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return JSONResponse(result)


def _translate_browser_reminder(reminder: dict[str, Any]) -> str:
    language = str(reminder.get("language", ""))
    if language not in LANGUAGE_CODES:
        raise ValueError("The reminder language is not supported.")
    client = genai.Client(api_key=_required_env("GEMINI_API_KEY"))
    prompt = f"""
Translate the medication reminder below into natural spoken {language}, using its native
script. Preserve the patient's name, medicine name, dosage, and instructions exactly;
do not add medical advice or change any details. Ask whether the patient has taken the
medicine or missed it. Return only the translated reminder, with no explanation.
Patient: {reminder["patient_name"]}
Medicine and instructions: {reminder["medicine"]}
Scheduled time: {reminder["time"]}
"""
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
    except Exception:
        logger.exception("Gemini could not translate browser medication reminder %s.", reminder.get("id"))
        raise
    translated = (response.text or "").strip()
    if not translated or len(translated) > 2500:
        raise RuntimeError("Gemini returned an invalid translated medication reminder.")
    return translated


@app.post("/api/reminders/{reminder_id}/browser-call")
def prepare_browser_reminder_call(reminder_id: str) -> JSONResponse:
    with STATE_LOCK:
        reminder = next(
            (item for item in MEDICATION_REMINDERS if item["id"] == reminder_id),
            None,
        )
        if reminder is None:
            raise HTTPException(status_code=404, detail="Medication reminder was not found.")
        if reminder.get("browser_fallback_pending") is not True:
            raise HTTPException(status_code=409, detail="No browser reminder call is pending.")
        reminder_snapshot = dict(reminder)

    try:
        _required_env("GEMINI_API_KEY")
        _required_env("SARVAM_API_KEY")
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        translated = _translate_browser_reminder(reminder_snapshot)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Gemini could not translate the medication reminder.") from exc

    language_code = LANGUAGE_CODES[reminder_snapshot["language"]]
    try:
        audio, cached = _get_cached_sarvam_tts(translated, language_code)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Sarvam TTS request failed.") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return JSONResponse({"text": translated, "audio": audio, "cached": cached})


@app.post("/api/reminders/{reminder_id}/response")
def record_browser_reminder_response(
    reminder_id: str,
    payload: MedicationReminderResponse,
) -> JSONResponse:
    with STATE_LOCK:
        reminder = next(
            (item for item in MEDICATION_REMINDERS if item["id"] == reminder_id),
            None,
        )
        if reminder is None:
            raise HTTPException(status_code=404, detail="Medication reminder was not found.")
        if reminder.get("browser_fallback_pending") is not True:
            raise HTTPException(status_code=409, detail="No browser reminder call is pending.")
        reminder["status"] = payload.status
        reminder["responded_at"] = datetime.now().astimezone().isoformat()
        reminder["browser_fallback_pending"] = False
        reminder["guardian_notification_status"] = "not_required" if payload.status == "Taken" else "pending"
        reminder_snapshot = dict(reminder)

    if payload.status == "Taken":
        return JSONResponse({"reminder": reminder_snapshot, "message": "Dose recorded as taken."})

    call_entry: dict[str, Any] | None = None
    if payload.status == "Refill Needed":
        patient_name = reminder_snapshot["patient_name"]
        medicine = reminder_snapshot["medicine"]
        result = {
            "intent": "Medicine Refill",
            "language": reminder_snapshot["language"],
            "patient_name": patient_name,
            "age": None,
            "doctor": None,
            "appointment_day": None,
            "appointment_time": None,
            "alternative_accepted": False,
            "chief_complaint": "Medication refill requested",
            "summary": f"{patient_name} needs a refill of {medicine}.",
            "detail": "Medication reminder call · Refill request recorded",
            "confirmation": "Your refill request has been recorded.",
            "guardian_update": f"Sahaaya update for {patient_name}: refill requested for {medicine}.",
            "urgent": False,
        }
        call_entry, _, _, _ = _make_call_entry(
            result,
            "Refill requested during medication reminder.",
            reminder_snapshot["phone"],
            LANGUAGE_CODES[reminder_snapshot["language"]],
            reminder_snapshot["guardian_phone"],
        )
        call_entry["reminder_id"] = reminder_id
        with STATE_LOCK:
            CALL_LOGS.insert(0, call_entry)
            del CALL_LOGS[MAX_CALL_LOGS:]
        guardian_message = (
            f"Sahaaya medication reminder: {patient_name} needs a refill of {medicine}. "
            "Please follow up with them."
        )
        message = "Refill request recorded; guardian SMS sent."
    else:
        guardian_message = (
            f"Sahaaya medication reminder: {reminder_snapshot['patient_name']} missed "
            f"{reminder_snapshot['medicine']} at {reminder_snapshot['time']}. "
            "Please check in with them. For medical advice, contact the clinic."
        )
        message = "Missed dose recorded; guardian SMS sent."
    try:
        _send_guardian_message(reminder_snapshot["guardian_phone"], guardian_message, sms_only=True)
    except (TwilioException, RuntimeError, requests.RequestException):
        logger.exception("Guardian SMS alert failed for browser reminder %s.", reminder_id)
        with STATE_LOCK:
            reminder["guardian_notification_status"] = "failed"
            reminder_snapshot = dict(reminder)
            if call_entry is not None:
                call_entry["notification_status"] = "failed"
        return JSONResponse(
            {
                "reminder": reminder_snapshot,
                "detail": f"{payload.status} was recorded, but the guardian SMS could not be sent.",
            },
            status_code=502,
        )

    with STATE_LOCK:
        reminder["guardian_notification_status"] = "sent"
        reminder_snapshot = dict(reminder)
        if call_entry is not None:
            call_entry["notification_status"] = "sent"
    return JSONResponse({"reminder": reminder_snapshot, "message": message})


def _classify_reminder_transcript(transcript: str, reminder: dict[str, Any]) -> str:
    client = genai.Client(api_key=_required_env("GEMINI_API_KEY"))
    prompt = f"""
Classify this medication reminder call transcript. Return only a JSON object with one
field, status, whose value is exactly "Taken", "Missed", or "Refill Needed".
Use "Refill Needed" when the patient says they are out of tablets or need more medicine.
Do not treat silence or uncertainty as confirmation that medicine was taken.
Patient: {reminder["patient_name"]}
Medicine: {reminder["medicine"]}
Transcript: {transcript}
"""
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        result = json.loads((response.text or "").strip())
    except (json.JSONDecodeError, TypeError) as exc:
        logger.exception("Gemini returned invalid medication reminder data.")
        raise RuntimeError("Medication reminder classification returned invalid data.") from exc
    except Exception:
        logger.exception("Gemini medication reminder classification failed.")
        raise

    status = result.get("status") if isinstance(result, dict) else None
    if status not in {"Taken", "Missed", "Refill Needed"}:
        raise RuntimeError("Gemini returned an unsupported medication reminder status.")
    return status


@app.post("/api/reminders/{reminder_id}/voice-reply")
async def record_voice_reminder_reply(
    reminder_id: str,
    file: UploadFile = File(...),
) -> JSONResponse:
    with STATE_LOCK:
        reminder = next(
            (item for item in MEDICATION_REMINDERS if item["id"] == reminder_id),
            None,
        )
        if reminder is None:
            raise HTTPException(status_code=404, detail="Medication reminder was not found.")
        reminder_snapshot = dict(reminder)

    try:
        audio = await file.read(MAX_RECORDING_BYTES + 1)
    finally:
        await file.close()
    if not audio:
        raise HTTPException(status_code=422, detail="A non-empty voice recording is required.")
    if len(audio) > MAX_RECORDING_BYTES:
        raise HTTPException(status_code=413, detail="Voice recording exceeds the configured size limit.")

    filename = Path(file.filename or "reminder-reply.wav").name
    content_type = file.content_type or "audio/wav"
    try:
        transcript, language_code = await run_in_threadpool(
            _transcribe_audio, audio, filename, content_type
        )
        status = await run_in_threadpool(
            _classify_reminder_transcript, transcript, reminder_snapshot
        )
    except (requests.RequestException, RuntimeError) as exc:
        logger.exception("Voice reply for medication reminder %s could not be processed.", reminder_id)
        raise HTTPException(status_code=502, detail="The medication voice reply could not be processed.") from exc
    except Exception as exc:
        logger.exception("Unexpected voice reply failure for medication reminder %s.", reminder_id)
        raise HTTPException(status_code=502, detail="The medication voice reply could not be processed.") from exc

    call_entry: dict[str, Any] | None = None
    if status == "Refill Needed":
        patient_name = reminder_snapshot["patient_name"]
        medicine = reminder_snapshot["medicine"]
        result = {
            "intent": "Medicine Refill",
            "language": reminder_snapshot["language"],
            "patient_name": patient_name,
            "age": None,
            "doctor": None,
            "appointment_day": None,
            "appointment_time": None,
            "alternative_accepted": False,
            "chief_complaint": "Medication refill requested",
            "summary": f"{patient_name} needs a refill of {medicine}.",
            "detail": "Medication reminder voice reply · Refill request recorded",
            "confirmation": "Your refill request has been recorded.",
            "guardian_update": f"Sahaaya update for {patient_name}: refill requested for {medicine}.",
            "urgent": False,
        }
        try:
            call_entry, _, _, _ = await run_in_threadpool(
                _make_call_entry,
                result,
                transcript,
                reminder_snapshot["phone"],
                language_code,
                reminder_snapshot["guardian_phone"],
            )
        except (RuntimeError, ValueError) as exc:
            logger.exception("Refill voice reply could not be added to the call log.")
            raise HTTPException(status_code=503, detail="The refill request could not be recorded.") from exc
        call_entry["reminder_id"] = reminder_id
        with STATE_LOCK:
            CALL_LOGS.insert(0, call_entry)
            del CALL_LOGS[MAX_CALL_LOGS:]

    now = datetime.now().astimezone().isoformat()
    with STATE_LOCK:
        reminder["status"] = status
        reminder["responded_at"] = now
        reminder["browser_fallback_pending"] = False
        reminder["guardian_notification_status"] = "not_required" if status == "Taken" else "pending"

    guardian_notification_status = "not_required"
    message = "Dose recorded as taken."
    if status in {"Missed", "Refill Needed"}:
        if status == "Missed":
            guardian_message = (
                f"Sahaaya medication reminder: {reminder_snapshot['patient_name']} reported "
                f"missing {reminder_snapshot['medicine']} at {reminder_snapshot['time']}. "
                "Please check in with them. For medical advice, contact the clinic."
            )
            message = "Missed dose recorded."
        else:
            guardian_message = (
                f"Sahaaya medication reminder: {reminder_snapshot['patient_name']} needs a "
                f"refill of {reminder_snapshot['medicine']}. Please follow up with them."
            )
            message = "Refill request recorded."
        try:
            await run_in_threadpool(
                _send_guardian_message,
                reminder_snapshot["guardian_phone"],
                guardian_message,
                sms_only=True,
            )
        except (TwilioException, RuntimeError, requests.RequestException):
            logger.exception("Guardian SMS failed for medication reminder voice reply %s.", reminder_id)
            guardian_notification_status = "failed"
            message += " The guardian SMS could not be sent."
        else:
            guardian_notification_status = "sent"
            message += " Guardian SMS sent."

    with STATE_LOCK:
        reminder["guardian_notification_status"] = guardian_notification_status
        reminder_snapshot = dict(reminder)
        if call_entry is not None:
            call_entry["notification_status"] = guardian_notification_status
    return JSONResponse({
        "transcript": transcript,
        "status": status,
        "reminder": reminder_snapshot,
        "call_entry": call_entry,
        "guardian_notification_status": guardian_notification_status,
        "message": message,
    })


def _process_vapi_end_of_call(
    message: dict[str, Any],
    reminder_id: str | None,
    transcript: str,
    recording_url: str | None,
    caller_phone: str,
) -> None:
    if reminder_id:
        with STATE_LOCK:
            reminder = next(
                (item for item in MEDICATION_REMINDERS if item["id"] == reminder_id),
                None,
            )
            if reminder is None:
                raise HTTPException(status_code=404, detail="Medication reminder was not found.")
            reminder_snapshot = dict(reminder)

        if not transcript.strip():
            with STATE_LOCK:
                reminder["status"] = "No Response"
                reminder["responded_at"] = datetime.now().astimezone().isoformat()
            return

        try:
            status = _classify_reminder_transcript(transcript, reminder_snapshot)
        except Exception:
            with STATE_LOCK:
                reminder["status"] = "Call Failed"
                reminder["last_call_error"] = "Unable to classify the Vapi call response."
            raise
        with STATE_LOCK:
            reminder["status"] = status
            reminder["responded_at"] = datetime.now().astimezone().isoformat()
        if status == "Refill Needed":
            result = {
                "intent": "Medicine Refill",
                "language": reminder_snapshot["language"],
                "patient_name": reminder_snapshot["patient_name"],
                "summary": f"{reminder_snapshot['patient_name']} needs a refill of {reminder_snapshot['medicine']}.",
                "detail": "Medication reminder call · Refill request recorded",
                "chief_complaint": "Medication refill requested",
                "guardian_update": "",
            }
            call_entry, _, _, _ = _make_call_entry(
                result,
                transcript,
                caller_phone or reminder_snapshot["phone"],
                LANGUAGE_CODES[reminder_snapshot["language"]],
            )
            call_entry["recording_url"] = recording_url
            with STATE_LOCK:
                CALL_LOGS.insert(0, call_entry)
                del CALL_LOGS[MAX_CALL_LOGS:]
        return

    if not transcript.strip():
        raise HTTPException(status_code=422, detail="Vapi call report did not include a transcript.")
    result = _classify_request(transcript, caller_phone or "Unknown caller", "unknown")
    result["language_name"] = result.get("language")
    result["original_transcript"] = transcript
    result["english_summary"] = result.get("summary")
    call_entry, _, _, _ = _make_call_entry(
        result,
        transcript,
        caller_phone or "Unknown caller",
        "unknown",
    )
    call_entry["recording_url"] = recording_url
    call_data = message.get("call")
    duration = call_data.get("durationSeconds") if isinstance(call_data, dict) else None
    call_entry["duration"] = str(duration or "0:15")
    with STATE_LOCK:
        CALL_LOGS.insert(0, call_entry)
        del CALL_LOGS[MAX_CALL_LOGS:]


@app.post("/vapi/webhook")
async def vapi_webhook(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Vapi webhook body must be valid JSON.") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Vapi webhook body must be a JSON object.")

    message = body.get("message", body)
    if not isinstance(message, dict):
        raise HTTPException(status_code=400, detail="Vapi webhook message must be a JSON object.")
    message_type = message.get("type")
    if message_type == "assistant-request":
        public_url = (os.getenv("PUBLIC_URL") or PUBLIC_URL or "").strip().rstrip("/")
        if not public_url:
            raise HTTPException(status_code=503, detail="PUBLIC_URL is not configured.")
        system_prompt = (
            "You are Sahaaya, an autonomous hospital voice receptionist for elderly patients. "
            "Speak warmly in the caller's language, and continue in the language the caller "
            "chooses. Supported languages are Kannada, Hindi, and Tamil. Current doctor availability: "
            f"{json.dumps(_doctor_schedule_snapshot(), ensure_ascii=False)}. "
            "If a doctor is full (booked == max), offer their next_slot. Collect what they need "
            "(appointment, medicine refill, or urgent nurse help) and confirm politely."
        )
        return JSONResponse({
            "assistant": {
                "firstMessage": (
                    "ನಮಸ್ಕಾರ, ಸಹಾಯಾ ಆಸ್ಪತ್ರೆಗೆ ಸ್ವಾಗತ. ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಬಹುದು? "
                    "नमस्ते, सहाय्या अस्पताल में आपका स्वागत है। मैं आपकी कैसे मदद कर सकता हूँ? "
                    "வணக்கம், சகாயா மருத்துவமனைக்கு வரவேற்கிறோம். நான் எப்படி உதவலாம்?"
                ),
                "model": {
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "system", "content": system_prompt}],
                },
                "serverUrl": f"{public_url}/vapi/webhook",
            },
        })

    if message_type == "end-of-call-report":
        call_data = message.get("call") if isinstance(message.get("call"), dict) else {}
        artifact = message.get("artifact") if isinstance(message.get("artifact"), dict) else {}
        metadata = message.get("metadata")
        if not isinstance(metadata, dict) or "type" not in metadata:
            metadata = call_data.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        transcript = artifact.get("transcript") or message.get("transcript") or ""
        recording_url = artifact.get("recordingUrl") or message.get("recordingUrl")
        customer = call_data.get("customer")
        caller_phone = customer.get("number", "") if isinstance(customer, dict) else ""
        reminder_id = (
            str(metadata.get("reminder_id"))
            if metadata.get("type") == "reminder" and metadata.get("reminder_id")
            else None
        )
        await run_in_threadpool(
            _process_vapi_end_of_call,
            message,
            reminder_id,
            str(transcript),
            str(recording_url) if recording_url else None,
            str(caller_phone),
        )
        return JSONResponse({"ok": True})

    return JSONResponse({"ok": True})


@app.get("/api/recording")
def proxy_recording(url: str) -> StreamingResponse:
    try:
        audio_url = _twilio_recording_audio_url(url)
        account_sid = _required_env("TWILIO_ACCOUNT_SID")
        auth_token = _required_env("TWILIO_AUTH_TOKEN")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="Twilio recording access is not configured.") from exc

    upstream: requests.Response | None = None
    try:
        upstream = requests.get(
            audio_url,
            auth=(account_sid, auth_token),
            stream=True,
            timeout=(10, 30),
        )
        upstream.raise_for_status()
    except requests.RequestException as exc:
        if upstream is not None:
            upstream.close()
        logger.exception("Twilio recording proxy request failed.")
        raise HTTPException(status_code=502, detail="Twilio recording could not be retrieved.") from exc
    if upstream is None:
        raise HTTPException(status_code=502, detail="Twilio recording could not be retrieved.")

    content_length = upstream.headers.get("Content-Length")
    if content_length:
        try:
            content_length_value = int(content_length)
        except ValueError:
            upstream.close()
            raise HTTPException(status_code=502, detail="Twilio returned an invalid recording length.")
        if content_length_value <= 0 or content_length_value > MAX_RECORDING_BYTES:
            upstream.close()
            raise HTTPException(status_code=413, detail="Twilio recording has an unsupported size.")

    def stream_recording() -> Any:
        total_bytes = 0
        try:
            for chunk in upstream.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > MAX_RECORDING_BYTES:
                    raise RuntimeError("Twilio recording exceeds the configured size limit.")
                yield chunk
            if total_bytes == 0:
                raise RuntimeError("Twilio returned an empty voice recording.")
        finally:
            upstream.close()

    response_headers = {
        "Cache-Control": "private, no-store",
        "Content-Disposition": 'inline; filename="patient-recording.wav"',
        "X-Content-Type-Options": "nosniff",
    }
    if content_length:
        response_headers["Content-Length"] = content_length
    return StreamingResponse(
        stream_recording(),
        media_type="audio/wav",
        headers=response_headers,
    )


@app.post("/api/tts")
def text_to_speech(payload: TTSRequest) -> JSONResponse:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text must not be blank.")

    requested_language = payload.language.strip().casefold()
    language_code = next(
        (code for language, code in LANGUAGE_CODES.items() if language.casefold() == requested_language),
        None,
    )
    if language_code is None:
        raise HTTPException(status_code=422, detail="Unsupported language.")

    try:
        _required_env("SARVAM_API_KEY")
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="Sarvam TTS is not configured.") from exc

    try:
        audio, cached = _get_cached_sarvam_tts(text, language_code)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Sarvam TTS request failed.") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return JSONResponse({"audio": audio, "cached": cached})


@app.post("/voice/incoming", name="voice_incoming")
async def voice_incoming(request: Request) -> Response:
    fields = await _twilio_form(request)
    _validate_twilio_request(request, fields)
    if not fields.get("From"):
        raise HTTPException(status_code=400, detail="Twilio caller number is missing.")

    response = VoiceResponse()
    response.say(
        "Welcome to Sahaaya. Please tell me what help you need, in your own language, after the beep.",
        language="en-IN",
    )
    response.record(
        action=str(request.url_for("voice_process")),
        method="POST",
        max_length=15,
        play_beep=True,
        trim="trim-silence",
    )
    response.say("We did not receive a recording. Please call again. Goodbye.", language="en-IN")
    response.hangup()
    return Response(content=str(response), media_type="application/xml")


@app.post("/voice/process", name="voice_process")
async def voice_process(request: Request) -> Response:
    fields = await _twilio_form(request)
    _validate_twilio_request(request, fields)
    recording_url = fields.get("RecordingUrl", "").strip()
    caller_phone = fields.get("From", "").strip()
    if not recording_url or not caller_phone:
        raise HTTPException(status_code=400, detail="RecordingUrl and caller number are required.")

    try:
        confirmation = await run_in_threadpool(
            _process_recording,
            recording_url,
            caller_phone,
        )
    except (requests.RequestException, RuntimeError, ValueError):
        logger.exception("Voice request could not be completed.")
        return _twiml_response(
            "I am sorry, we could not complete your request right now. "
            "Please try again shortly or contact the clinic. Goodbye."
        )
    except Exception:
        logger.exception("Unexpected voice workflow failure.")
        return _twiml_response(
            "I am sorry, our voice service is temporarily unavailable. "
            "Please try again shortly. Goodbye."
        )
    return _twiml_response(confirmation)


@app.post("/voice/reminder-script/{reminder_id}", name="reminder_script")
async def medication_reminder_script(reminder_id: str, request: Request) -> Response:
    fields = await _twilio_form(request)
    _validate_twilio_request(request, fields)
    with STATE_LOCK:
        reminder = next(
            (item for item in MEDICATION_REMINDERS if item["id"] == reminder_id),
            None,
        )
        reminder_snapshot = dict(reminder) if reminder else None
    if reminder_snapshot is None:
        raise HTTPException(status_code=404, detail="Medication reminder was not found.")

    try:
        public_url = _required_env("PUBLIC_URL").rstrip("/")
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="PUBLIC_URL is not configured.") from exc
    parsed_public_url = urlparse(public_url)
    if parsed_public_url.scheme != "https" or not parsed_public_url.hostname:
        raise HTTPException(status_code=503, detail="PUBLIC_URL must be a public HTTPS base URL.")

    response = VoiceResponse()
    gather = response.gather(
        num_digits=1,
        action=f"{public_url}/voice/reminder-response/{reminder_id}",
        method="POST",
        timeout=8,
        input="dtmf speech",
    )
    gather.say(
        REMINDER_PROMPTS[reminder_snapshot["language"]],
        language=LANGUAGE_CODES[reminder_snapshot["language"]],
    )
    response.say(
        "We did not receive a response. Please follow your prescribed instructions. Goodbye.",
        language="en-IN",
    )
    response.hangup()
    return Response(content=str(response), media_type="application/xml")


@app.post("/voice/reminder-response/{reminder_id}", name="reminder_response")
async def medication_reminder_response(reminder_id: str, request: Request) -> Response:
    fields = await _twilio_form(request)
    _validate_twilio_request(request, fields)
    digits = fields.get("Digits", "")
    if digits not in {"1", "2"}:
        return _twiml_response("I did not receive a valid response. Please follow your prescribed instructions. Goodbye.")

    with STATE_LOCK:
        reminder = next(
            (item for item in MEDICATION_REMINDERS if item["id"] == reminder_id),
            None,
        )
        if reminder is None:
            raise HTTPException(status_code=404, detail="Medication reminder was not found.")
        reminder["status"] = "Taken" if digits == "1" else "Missed"
        reminder["responded_at"] = datetime.now().astimezone().isoformat()
        reminder_snapshot = dict(reminder)

    if digits == "1":
        return _twiml_response("Thank you, I have recorded that you took your medicine.")

    guardian_message = (
        f"Sahaaya medication reminder: {reminder_snapshot['patient_name']} reported missing "
        f"a dose at {reminder_snapshot['time']}. Please check in with them. "
        "For medical advice, contact the clinic."
    )
    try:
        await run_in_threadpool(
            _send_guardian_message,
            reminder_snapshot["guardian_phone"],
            guardian_message,
        )
    except (TwilioException, RuntimeError, requests.RequestException):
        logger.exception("Guardian alert failed for missed medication reminder %s.", reminder_id)
        with STATE_LOCK:
            reminder["guardian_notification_status"] = "failed"
        return _twiml_response(
            "Okay, I have noted that you missed it. I could not inform your family just now. "
            "Please contact the clinic."
        )

    with STATE_LOCK:
        reminder["guardian_notification_status"] = "sent"
    return _twiml_response("Okay, I have noted that you missed it and informed your family.")


def _normalized_reminder_time(value: str) -> str:
    for time_format in ("%I:%M %p", "%H:%M"):
        try:
            return datetime.strptime(value.strip().upper(), time_format).strftime("%I:%M %p")
        except ValueError:
            continue
    raise ValueError("Reminder time must use HH:MM or HH:MM AM/PM format.")


async def _trigger_due_medication_reminders(now: datetime | None = None) -> None:
    scheduled_at = now or datetime.now()
    current_time = scheduled_at.strftime("%I:%M %p")
    today = scheduled_at.date().isoformat()
    due_reminder_ids: list[str] = []
    with STATE_LOCK:
        for reminder in MEDICATION_REMINDERS:
            if reminder.get("demo") or reminder.get("status") != "Scheduled":
                continue
            if reminder.get("last_triggered_date") == today:
                continue
            try:
                reminder_time = _normalized_reminder_time(str(reminder.get("time", "")))
            except ValueError:
                logger.error("Skipping reminder %s with an invalid scheduled time.", reminder["id"])
                continue
            if reminder_time != current_time:
                continue

            reminder["status"] = "Calling..."
            reminder["last_triggered_date"] = today
            reminder["last_triggered_at"] = scheduled_at.isoformat()
            reminder["scheduler_log"] = f"Auto-triggered by Sahaaya Scheduler at {current_time}"
            logger.info("%s for reminder %s", reminder["scheduler_log"], reminder["id"])
            due_reminder_ids.append(reminder["id"])

    for reminder_id in due_reminder_ids:
        try:
            await run_in_threadpool(trigger_outbound_reminder, reminder_id)
        except (HTTPException, ReminderCallError):
            logger.exception("Scheduled medication reminder call failed for %s.", reminder_id)
            with STATE_LOCK:
                reminder = next(
                    (item for item in MEDICATION_REMINDERS if item["id"] == reminder_id),
                    None,
                )
                if reminder is not None and reminder["status"] == "Calling...":
                    reminder["status"] = "Call Failed"
                    reminder["last_call_error"] = "Unable to place the scheduled reminder call."


async def _medication_reminder_scheduler() -> None:
    while True:
        await _trigger_due_medication_reminders()
        await asyncio.sleep(15)

