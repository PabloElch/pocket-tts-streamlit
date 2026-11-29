import hmac
import hashlib
import io
import json
import os
import re
import tempfile
import uuid
from urllib.parse import quote
import subprocess
import librosa
import numpy as np
import requests
import soundfile as sf
import streamlit as st
from pocket_tts import TTSModel


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Lenchos Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)
# =========================================================
# PROFESSIONAL STUDIO THEME
# =========================================================

st.markdown(
    """
<style>
.stApp { background: radial-gradient(circle at 10% 0%, rgba(124,92,255,.14), transparent 30%), radial-gradient(circle at 90% 10%, rgba(64,180,255,.08), transparent 28%), #090b10; color: #f4f6fb; }
[data-testid="stSidebar"] { background: #080a0f; border-right: 1px solid rgba(255,255,255,.08); }
[data-testid="stHeader"] { background: transparent; }
.stApp button[kind="primary"] { border: 0; background: linear-gradient(135deg, #7c5cff, #5d7cff); box-shadow: 0 12px 30px rgba(92,120,255,.20); }
.stApp button[kind="primary"]:hover { filter: brightness(1.08); border: 0; }
[data-testid="stTextArea"] textarea { background: #0d1118; border: 1px solid rgba(255,255,255,.10); border-radius: 14px; line-height: 1.55; }
[data-testid="stTextInput"] input, div[data-baseweb="select"] > div { background: #0d1118; border-radius: 12px; }
.studio-hero { padding: 18px 0 8px; }
.studio-kicker { color: #a18fff; font-size: .72rem; font-weight: 800; letter-spacing: .14em; }
.studio-hero h1 { font-size: clamp(2rem, 4vw, 3.3rem); letter-spacing: -.055em; margin: 5px 0; }
.studio-hero p { color: #8f98aa; max-width: 760px; margin-top: 8px; }
.studio-card { background: linear-gradient(180deg, rgba(21,26,36,.94), rgba(13,17,24,.94)); border: 1px solid rgba(255,255,255,.09); border-radius: 20px; padding: 22px; margin: 10px 0 18px; box-shadow: 0 18px 60px rgba(0,0,0,.16); }
.studio-card h3 { margin: 0 0 5px; }
.studio-card p { color: #8f98aa; margin: 0; font-size: .88rem; }
hr { border-color: rgba(255,255,255,.08); }
footer { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)



# =========================================================
# PRIVATE APP ACCESS
# =========================================================

try:
    APP_PASSWORD = str(st.secrets.get("APP_PASSWORD", ""))
except Exception:
    APP_PASSWORD = ""

if not APP_PASSWORD:
    st.error("App password is not configured. Contact the app owner.")
    st.stop()

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🎙️ Lenchos Studio")
    st.caption("Your private AI voice library and conversation studio.")

    password = st.text_input(
        "Enter your private app password",
        type="password",
    )

    if st.button("Unlock Studio", type="primary"):
        if hmac.compare_digest(password, APP_PASSWORD):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect password.")

    st.stop()


# =========================================================
# CONFIGURATION
# =========================================================

BUCKET = "lenchos-voices"
LIBRARY_FILE = "library.json"

BUILTIN_VOICES = {
    "alba": ("Alba", "F", "Feminine voice"),
    "jean": ("Jean", "M", "Masculine voice"),
    "javert": ("Javert", "M", "Masculine voice"),
    "marius": ("Marius", "M", "Masculine voice"),
    "jane": ("Jane", "F", "Feminine voice"),
    "mary": ("Mary", "F", "Feminine voice"),
    "michael": ("Michael", "M", "Masculine voice"),
    "paul": ("Paul", "M", "Masculine voice"),
    "peter_yearsley": ("Peter Yearsley", "M", "Masculine voice"),
    "stuart_bell": ("Stuart Bell", "M", "Masculine voice"),
    "vera": ("Vera", "F", "Feminine voice"),
}


# =========================================================
# SUPABASE CONFIGURATION
# =========================================================

def get_supabase_config():
    try:
        base_url = str(st.secrets["SUPABASE_URL"]).rstrip("/")
        key = str(st.secrets["SUPABASE_SERVICE_ROLE_KEY"])

        if not base_url or not key:
            return None, None

        return base_url, key

    except Exception:
        return None, None


def storage_headers(key, content_type="application/octet-stream"):
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": content_type,
    }


def object_url(base, bucket, path):
    encoded_bucket = quote(bucket, safe="")
    encoded_path = quote(path, safe="/")

    return (
        f"{base}/storage/v1/object/"
        f"{encoded_bucket}/{encoded_path}"
    )


def is_missing_object(response):
    """Identify a missing object without hiding other storage errors."""

    if response.status_code == 404:
        return True

    if response.status_code != 400:
        return False

    message = response.text.lower()

    missing_messages = [
        "object not found",
        "object does not exist",
        "no such key",
        "not found",
    ]

    return any(item in message for item in missing_messages)


def download_object(path, missing_ok=False):
    base, key = get_supabase_config()

    if not base or not key:
        raise RuntimeError("Supabase storage is not configured.")

    response = requests.get(
        object_url(base, BUCKET, path),
        headers=storage_headers(key),
        timeout=60,
    )

    if is_missing_object(response) and missing_ok:
        return None

    if not response.ok:
        raise RuntimeError(
            f"Supabase download failed "
            f"(HTTP {response.status_code}): {response.text}"
        )

    return response.content


def upload_object(path, data, content_type="application/octet-stream"):
    base, key = get_supabase_config()

    if not base or not key:
        raise RuntimeError("Supabase storage is not configured.")

    headers = storage_headers(key, content_type)
    headers["x-upsert"] = "true"

    response = requests.post(
        object_url(base, BUCKET, path),
        headers=headers,
        data=data,
        timeout=120,
    )

    if not response.ok:
        raise RuntimeError(
            f"Supabase upload failed "
            f"(HTTP {response.status_code}): {response.text}"
        )


def delete_object(path):
    base, key = get_supabase_config()

    if not base or not key:
        raise RuntimeError("Supabase storage is not configured.")

    response = requests.delete(
        f"{base}/storage/v1/object/{quote(BUCKET, safe='')}",
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        json={"prefixes": [path]},
        timeout=60,
    )

    if not response.ok:
        raise RuntimeError(
            f"Supabase deletion failed "
            f"(HTTP {response.status_code}): {response.text}"
        )


# =========================================================
# PERMANENT VOICE LIBRARY
# =========================================================

def load_library():
    data = download_object(LIBRARY_FILE, missing_ok=True)

    # The first visit will not have a library.json yet.
    if data is None:
        return []

    try:
        voices = json.loads(data.decode("utf-8"))

        if not isinstance(voices, list):
            raise ValueError("Library data must be a list.")

        return voices

    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        raise RuntimeError(
            "Your saved voice library index is invalid."
        )


def save_library(voices):
    data = json.dumps(
        voices,
        indent=2,
        ensure_ascii=False,
    ).encode("utf-8")

    upload_object(
        LIBRARY_FILE,
        data,
        "application/json",
    )


# =========================================================
# POCKET TTS MODEL
# =========================================================

@st.cache_resource
def load_model():
    hf_token = st.secrets.get("HF_TOKEN")

    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN is missing from Streamlit Secrets."
        )

    os.environ["HF_TOKEN"] = hf_token

    return TTSModel.load_model()


@st.cache_resource
def load_builtin_state(voice_id):
    return load_model().get_state_for_audio_prompt(voice_id)


@st.cache_resource
def load_custom_state(audio_bytes):
    model = load_model()
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False,
        ) as temp:
            temp.write(audio_bytes)
            temp_path = temp.name

        return model.get_state_for_audio_prompt(temp_path)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def get_voice_state(voice_key, library):
    if voice_key.startswith("builtin:"):
        voice_id = voice_key.split(":", 1)[1]

        if voice_id not in BUILTIN_VOICES:
            raise ValueError("Unknown built-in voice.")

        return load_builtin_state(voice_id)

    if voice_key.startswith("custom:"):
        voice_id = voice_key.split(":", 1)[1]

        voice = next(
            (item for item in library if item["id"] == voice_id),
            None,
        )

        if voice is None:
            raise ValueError("This saved voice no longer exists.")

        audio_bytes = download_object(voice["file"])

        return load_custom_state(audio_bytes)

    raise ValueError("Invalid voice selection.")


# =========================================================
# AUDIO UTILITIES
# =========================================================

def generate_audio(state, text):
    audio = load_model().generate_audio(
        state,
        text,
        copy_state=True,
    )

    return audio.detach().cpu().numpy().astype(np.float32)


def change_speed(audio, speed):
    if speed == 1.0:
        return audio

    return librosa.effects.time_stretch(
        audio.astype(np.float32),
        rate=speed,
    )


def make_wav(audio, sample_rate):
    buffer = io.BytesIO()

    sf.write(
        buffer,
        audio,
        sample_rate,
        format="WAV",
    )

    return buffer.getvalue()



# =========================================================
# SINGLE VOICE GENERATION HELPERS
# =========================================================

def single_cache_key(script, voice, speed):
    payload = {
        "type": "single",
        "script": script,
        "voice": voice,
        "speed": float(speed),
        "cache_version": 1,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def split_single_script(text, max_chars=900):
    """Split long narration into recoverable natural chunks."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        raise ValueError("Your narration is empty.")
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = re.split(r"(?<=[.!?…])\s+", cleaned)
    chunks = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_chars:
            words = sentence.split()
            buf = ""
            for word in words:
                candidate = f"{buf} {word}".strip()
                if len(candidate) > max_chars and buf:
                    chunks.append(buf)
                    buf = word
                else:
                    buf = candidate
            if buf:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(buf)
            continue

        candidate = f"{current} {sentence}".strip()
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        chunks.append(current)
    return chunks


def wav_to_mp3(wav_bytes):
    """Convert WAV bytes to 128 kbps MP3 with ffmpeg."""
    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0", "-vn", "-codec:a", "libmp3lame",
            "-b:a", "128k", "-f", "mp3", "pipe:1",
        ],
        input=wav_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return result.stdout


# =========================================================
# CONVERSATION SCRIPT PARSER
# =========================================================

def conversation_cache_key(script, voice_a, voice_b, speed_a, speed_b):
    """Identify reusable chunks for this exact script and voice configuration."""
    payload = {
        "script": script,
        "voice_a": voice_a,
        "voice_b": voice_b,
        "speed_a": float(speed_a),
        "speed_b": float(speed_b),
        "cache_version": 1,
    }

    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def parse_script(script):
    turns = []
    current_speaker = None

    for line in script.splitlines():
        line = line.strip()

        if not line:
            continue

        match = re.match(
            r"^([AB])\s*:\s*(.*)$",
            line,
            re.IGNORECASE,
        )

        if match:
            current_speaker = match.group(1).upper()
            content = match.group(2).strip()

            if content:
                turns.append({
                    "speaker": current_speaker,
                    "text": content,
                })

        elif current_speaker and turns:
            turns[-1]["text"] += " " + line

        else:
            raise ValueError(
                "Start each conversation turn with A: or B:."
            )

    if not turns:
        raise ValueError("Your script is empty.")

    if {turn["speaker"] for turn in turns} != {"A", "B"}:
        raise ValueError("Include at least one A: and one B: turn.")

    return turns


# =========================================================
# LOAD STORAGE AND LIBRARY
# =========================================================

base_url, api_key = get_supabase_config()
storage_ready = bool(base_url and api_key)

if storage_ready:
    try:
        library = load_library()

    except Exception as error:
        library = []
        st.error("Could not load your saved voice library.")
        st.exception(error)
        st.stop()

else:
    library = []


# =========================================================
# APP HEADER AND NAVIGATION
# =========================================================

st.markdown(
    """
    <div class="studio-hero">
        <div class="studio-kicker">LENCHOS STUDIO</div>
        <h1>Create natural AI voice.</h1>
        <p>Single narration, two-person conversations, and permanent voice cloning in one private workspace.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.radio(
    "Workspace",
    [
        "✨ Single Voice",
        "🎧 Conversation",
        "🎭 Voice Library",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

st.divider()


# =========================================================
# VOICE OPTIONS
# =========================================================

def voice_options():
    result = [
        "builtin:" + voice_id
        for voice_id in BUILTIN_VOICES
    ]

    for voice in library:
        result.append("custom:" + voice["id"])

    return result


def voice_label(key):
    if key.startswith("builtin:"):
        voice_id = key.split(":", 1)[1]
        name, gender, description = BUILTIN_VOICES[voice_id]

        return f"{name} ({gender}) — {description}"

    voice_id = key.split(":", 1)[1]

    voice = next(
        item for item in library if item["id"] == voice_id
    )

    return (
        f"⭐ {voice['name']} ({voice['gender']}) "
        f"— {voice['description']} [Saved]"
    )


# =========================================================
# VOICE LIBRARY PAGE
# =========================================================

if page == "🎭 Voice Library":

    st.markdown(
        """
        <div class="studio-card">
            <h3>Permanent Voice Library</h3>
            <p>Clone a voice once, save it permanently, and reuse it across every generation mode.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not storage_ready:
        st.warning(
            "Persistent storage is not connected. "
            "Check your Supabase credentials in Streamlit Secrets."
        )
        st.stop()

    st.write(
        "Clone a voice once, save it, and reuse it "
        "whenever you create a conversation."
    )

    st.subheader("Add a new voice")

    uploaded = st.file_uploader(
        "Upload a clear voice recording",
        type=["wav"],
        help="Upload a clean WAV recording of up to 30 seconds.",
    )

    if uploaded:
        st.audio(uploaded.getvalue(), format="audio/wav")

    name = st.text_input(
        "Voice name",
        placeholder="Example: My Podcast Voice",
    )

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender label",
            ["F", "M", "Other / Not specified"],
        )

    with col2:
        description = st.text_input(
            "Voice description",
            placeholder="Deep, calm, conversational...",
        )

    consent = st.checkbox(
        "I own this voice or have explicit permission to clone it."
    )

    if st.button(
        "✨ Clone and Save Voice Permanently",
        type="primary",
        use_container_width=True,
        disabled=not storage_ready,
    ):

        if not uploaded:
            st.warning("Upload a WAV recording first.")

        elif not name.strip():
            st.warning("Enter a name for this voice.")

        elif not consent:
            st.warning("Please confirm permission to clone this voice.")

        elif any(
            voice["name"].lower() == name.strip().lower()
            for voice in library
        ):
            st.warning("A voice with this name already exists.")

        else:
            temp_path = None

            try:
                with st.spinner("Processing and saving your voice..."):

                    raw_audio = uploaded.getvalue()

                    audio, sample_rate = sf.read(
                        io.BytesIO(raw_audio),
                        dtype="float32",
                    )

                    if audio.ndim == 2:
                        audio = np.mean(audio, axis=1)

                    if len(audio) == 0:
                        raise ValueError("The recording is empty.")

                    if sample_rate != 24000:
                        audio = librosa.resample(
                            audio,
                            orig_sr=sample_rate,
                            target_sr=24000,
                        )
                        sample_rate = 24000

                    # Keep only the first 30 seconds.
                    audio = audio[: int(sample_rate * 30)]

                    if len(audio) == 0:
                        raise ValueError("The recording is too short.")

                    normalized_wav = make_wav(audio, sample_rate)

                    # Verify Pocket TTS can process the recording.
                    with tempfile.NamedTemporaryFile(
                        suffix=".wav",
                        delete=False,
                    ) as temp:
                        temp.write(normalized_wav)
                        temp_path = temp.name

                    try:
                        load_model().get_state_for_audio_prompt(temp_path)

                    finally:
                        if temp_path and os.path.exists(temp_path):
                            os.remove(temp_path)
                            temp_path = None

                    voice_id = str(uuid.uuid4())
                    file_path = f"voices/{voice_id}.wav"

                    # Save the original recording to Supabase.
                    upload_object(
                        file_path,
                        normalized_wav,
                        "audio/wav",
                    )

                    new_voice = {
                        "id": voice_id,
                        "name": name.strip(),
                        "gender": gender,
                        "description": (
                            description.strip()
                            or "Custom cloned voice"
                        ),
                        "file": file_path,
                    }

                    updated_library = library + [new_voice]

                    save_library(updated_library)

                st.success(
                    f"{name.strip()} has been saved permanently!"
                )

                st.rerun()

            except Exception as error:
                st.error("Voice cloning or saving failed.")
                st.exception(error)

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    # -----------------------------------------------------
    # SAVED VOICES
    # -----------------------------------------------------

    st.divider()
    st.subheader(f"Saved voices ({len(library)})")

    if not library:
        st.info(
            "Your permanent voice library is currently empty. "
            "Add your first voice above."
        )

    for voice in library:

        with st.expander(
            f"⭐ {voice['name']} ({voice['gender']})"
        ):

            st.write(voice["description"])

            
            if st.button(
                f"▶ Preview {voice['name']}",
                key=f"preview_button_{voice['id']}",
            ):
                try:
                    with st.spinner("Generating voice preview..."):
                        state = get_voice_state(
                            "custom:" + voice["id"],
                            library,
                        )

                        audio = generate_audio(
                            state,
                            "Hello! Welcome to Lenchos Studio. "
                            "This is a preview of my saved voice.",
                        )

                        audio_key = "preview_audio_" + voice["id"]

                        st.session_state[audio_key] = make_wav(
                            audio,
                            load_model().sample_rate,
                        )

                except Exception as error:
                    st.error("Preview failed.")
                    st.exception(error)

            audio_key = "preview_audio_" + voice["id"]

            if audio_key in st.session_state:
                preview_audio = st.session_state[audio_key]

                if isinstance(preview_audio, (bytes, bytearray)):
                    st.audio(
                        bytes(preview_audio),
                        format="audio/wav",
                    )
                else:
                    st.error("Preview audio data is invalid.")


            if st.button(
                f"Delete {voice['name']}",
                key=f"delete_{voice['id']}",
            ):

                try:
                    delete_object(voice["file"])

                    updated_library = [
                        item for item in library
                        if item["id"] != voice["id"]
                    ]

                    save_library(updated_library)

                    st.success("Voice deleted from your library.")
                    st.rerun()

                except Exception as error:
                    st.error("Could not delete this voice.")
                    st.exception(error)


# =========================================================
# SINGLE VOICE STUDIO
# =========================================================

elif page == "✨ Single Voice":

    st.markdown(
        """
        <div class="studio-card">
            <h3>Single Voice Generator</h3>
            <p>Choose one voice, paste your narration, and generate it. No A: / B: labels are needed.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    options = voice_options()

    if not options:
        st.error("No voices are available.")
        st.stop()

    col1, col2 = st.columns([1.35, 1])

    with col1:
        single_voice = st.selectbox(
            "Voice",
            options,
            format_func=voice_label,
            key="single_voice",
        )

    with col2:
        single_speed = st.slider(
            "Speaking speed",
            min_value=0.75,
            max_value=1.35,
            value=1.0,
            step=0.05,
            key="single_speed",
        )

    st.markdown(
        '<div class="section-title">Narration script</div>',
        unsafe_allow_html=True,
    )

    single_script = st.text_area(
        "Narration",
        placeholder=(
            "Paste your narration here...\n\n"
            "No speaker labels are required. Just write exactly what you want spoken."
        ),
        height=330,
        label_visibility="collapsed",
        key="single_script",
    )

    chunks_text = split_single_script(single_script) if single_script.strip() else []
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Characters", f"{len(single_script.strip()):,}")
    with c2:
        st.metric("Generation chunks", len(chunks_text))
    with c3:
        st.metric("Export", "WAV + MP3")

    single_key = single_cache_key(single_script, single_voice, single_speed)
    cached_key = st.session_state.get("single_cache_key")
    cached_chunks = st.session_state.get("single_chunks", [])

    if cached_key == single_key and cached_chunks:
        completed = sum(chunk is not None for chunk in cached_chunks)
        if completed < len(cached_chunks):
            st.info(
                f"Saved progress: {completed}/{len(cached_chunks)} chunks. "
                "Generate again to resume from the first unfinished chunk."
            )

    if st.button(
        "🎙️ Generate Voice",
        type="primary",
        use_container_width=True,
        key="generate_single_voice",
    ):
        try:
            chunks_text = split_single_script(single_script)

            if (
                st.session_state.get("single_cache_key") != single_key
                or len(st.session_state.get("single_chunks", [])) != len(chunks_text)
            ):
                st.session_state["single_cache_key"] = single_key
                st.session_state["single_chunks"] = [None] * len(chunks_text)

            chunks = st.session_state["single_chunks"]

            with st.spinner("Loading selected voice..."):
                state = get_voice_state(single_voice, library)

            model = load_model()
            sample_rate = model.sample_rate
            completed = sum(chunk is not None for chunk in chunks)
            progress = st.progress(completed / len(chunks_text))
            status = st.empty()

            for index, text_chunk in enumerate(chunks_text):
                if chunks[index] is not None:
                    continue

                status.write(f"Generating chunk {index + 1}/{len(chunks_text)}...")
                audio = generate_audio(state, text_chunk)
                audio = change_speed(audio, single_speed)

                chunks[index] = audio
                st.session_state["single_chunks"] = chunks
                completed += 1
                progress.progress(completed / len(chunks_text))

            status.write("Combining narration and creating MP3...")

            silence = np.zeros(int(sample_rate * 0.18), dtype=np.float32)
            parts = []
            for index, chunk in enumerate(chunks):
                parts.append(chunk)
                if index < len(chunks) - 1:
                    parts.append(silence)

            final_audio = np.concatenate(parts)
            wav = make_wav(final_audio, sample_rate)
            mp3 = wav_to_mp3(wav)

            st.session_state["single_final_wav"] = wav
            st.session_state["single_final_mp3"] = mp3
            st.session_state["single_final_duration"] = len(final_audio) / sample_rate
            st.session_state["single_final_key"] = single_key

            progress.empty()
            status.empty()
            st.success(
                f"Your narration is ready — {st.session_state['single_final_duration']:.1f} seconds."
            )

        except Exception as error:
            st.error(
                "Generation stopped. Completed chunks are saved in this session. "
                "Click Generate Voice again to resume."
            )
            st.exception(error)

    if (
        st.session_state.get("single_final_wav")
        and st.session_state.get("single_final_key") == single_key
    ):
        st.markdown(
            """
            <div class="studio-card">
                <h3>Your finished narration</h3>
                <p>Preview the WAV and export the production MP3.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Duration", f"{st.session_state['single_final_duration']:.1f}s")
        with c2:
            st.metric("MP3", "128 kbps")

        st.audio(st.session_state["single_final_wav"], format="audio/wav")

        st.download_button(
            "⬇️ Download narration MP3",
            data=st.session_state["single_final_mp3"],
            file_name="lenchos_studio_narration.mp3",
            mime="audio/mpeg",
            use_container_width=True,
        )


# =========================================================
# CONVERSATION STUDIO
# =========================================================

elif page == "🎧 Conversation":

    st.markdown(
        """
        <div class="studio-card">
            <h3>Two-Person Conversation</h3>
            <p>Give Speaker A and Speaker B separate voices, then write your dialogue using the A: / B: format.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not storage_ready:
        st.info(
            "Built-in voices are available. "
            "Connect Supabase to use permanently saved cloned voices."
        )

    options = voice_options()

    col_a, col_b = st.columns(2)

    # -----------------------------------------------------
    # SPEAKER A
    # -----------------------------------------------------

    with col_a:

        st.subheader("🅰️ Speaker A")

        voice_a = st.selectbox(
            "Choose voice A",
            options,
            format_func=voice_label,
            key="speaker_a",
        )

        speed_a = st.slider(
            "Speaking speed A",
            min_value=0.75,
            max_value=1.35,
            value=1.0,
            step=0.05,
            key="speed_a",
        )

        if st.button("▶ Preview A", use_container_width=True):

            try:
                state = get_voice_state(voice_a, library)

                audio = generate_audio(
                    state,
                    "Hello! Welcome to Lenchos Studio.",
                )

                audio = change_speed(audio, speed_a)

                st.session_state["preview_a"] = make_wav(
                    audio,
                    load_model().sample_rate,
                )

            except Exception as error:
                st.error("Preview A failed.")
                st.exception(error)

        if "preview_a" in st.session_state:
            st.audio(st.session_state["preview_a"])

    # -----------------------------------------------------
    # SPEAKER B
    # -----------------------------------------------------

    with col_b:

        st.subheader("🅱️ Speaker B")

        voice_b = st.selectbox(
            "Choose voice B",
            options,
            index=min(1, len(options) - 1),
            format_func=voice_label,
            key="speaker_b",
        )

        speed_b = st.slider(
            "Speaking speed B",
            min_value=0.75,
            max_value=1.35,
            value=1.0,
            step=0.05,
            key="speed_b",
        )

        if st.button("▶ Preview B", use_container_width=True):

            try:
                state = get_voice_state(voice_b, library)

                audio = generate_audio(
                    state,
                    "Hello! It's great to be here.",
                )

                audio = change_speed(audio, speed_b)

                st.session_state["preview_b"] = make_wav(
                    audio,
                    load_model().sample_rate,
                )

            except Exception as error:
                st.error("Preview B failed.")
                st.exception(error)

        if "preview_b" in st.session_state:
            st.audio(st.session_state["preview_b"])

    # -----------------------------------------------------
    # CONVERSATION SCRIPT
    # -----------------------------------------------------

    st.divider()
    st.subheader("Write your script")

    script = st.text_area(
        "A: and B: conversation",
        value="""A: Hey! How are you doing today?
B: I'm doing great! What about you?
A: I'm good too. Have you heard about Lenchos Studio?
B: Yes! We can save cloned voices and reuse them.
A: That's right. Let's make our own podcast.
B: Sounds amazing!""",
        height=260,
    )

    cache_key = conversation_cache_key(
        script,
        voice_a,
        voice_b,
        speed_a,
        speed_b,
    )

    cached_key = st.session_state.get("conversation_cache_key")
    cached_chunks = st.session_state.get("conversation_chunks", [])

    if cached_key == cache_key and cached_chunks:
        completed_count = sum(chunk is not None for chunk in cached_chunks)
        st.caption(
            f"Saved progress: {completed_count} of {len(cached_chunks)} turns. "
            "Generate again to resume from the first unfinished turn."
        )

    if st.button(
        "🎙️ Generate / Resume Conversation",
        type="primary",
        use_container_width=True,
    ):

        try:
            turns = parse_script(script)

            # A changed script, voice, or speed starts a separate cache.
            # An unchanged setup reuses every successfully generated turn.
            if (
                st.session_state.get("conversation_cache_key") != cache_key
                or len(st.session_state.get("conversation_chunks", [])) != len(turns)
            ):
                st.session_state["conversation_cache_key"] = cache_key
                st.session_state["conversation_chunks"] = [None] * len(turns)

            chunks = st.session_state["conversation_chunks"]
            model = load_model()

            with st.spinner("Loading selected voices..."):
                states = {
                    "A": get_voice_state(voice_a, library),
                    "B": get_voice_state(voice_b, library),
                }

            speeds = {
                "A": speed_a,
                "B": speed_b,
            }

            sample_rate = model.sample_rate
            completed_count = sum(chunk is not None for chunk in chunks)
            progress = st.progress(completed_count / len(turns))
            status = st.empty()

            for index, turn in enumerate(turns):

                # Never regenerate a turn that was already completed.
                if chunks[index] is not None:
                    continue

                speaker = turn["speaker"]

                status.write(
                    f"Generating turn {index + 1}/{len(turns)} "
                    f"— Speaker {speaker} "
                    f"({completed_count} already saved)"
                )

                audio = generate_audio(
                    states[speaker],
                    turn["text"],
                )

                audio = change_speed(
                    audio,
                    speeds[speaker],
                )

                # Save immediately after each successful turn. Streamlit keeps
                # session_state across reruns, so a later failure can resume.
                chunks[index] = audio
                st.session_state["conversation_chunks"] = chunks
                completed_count += 1

                progress.progress(completed_count / len(turns))

            status.write("Combining all saved turns...")

            silence = np.zeros(
                int(sample_rate * 0.25),
                dtype=np.float32,
            )

            parts = []
            for index, chunk in enumerate(chunks):
                parts.append(chunk)
                if index < len(chunks) - 1:
                    parts.append(silence)

            final_audio = np.concatenate(parts)
            wav = make_wav(final_audio, sample_rate)

            mp3 = wav_to_mp3(wav)

            st.session_state["final_audio"] = wav
            st.session_state["final_mp3"] = mp3
            st.session_state["final_duration"] = (
                len(final_audio) / sample_rate
            )
            st.session_state["final_cache_key"] = cache_key

            progress.empty()
            status.empty()

            st.success(
                f"Your full conversation is ready! "
                f"Used {len(turns)} saved/generated turns."
            )

        except Exception as error:
            st.error(
                "Generation stopped. Your completed turns are saved in this "
                "session. Click Generate / Resume Conversation again to "
                "continue from the first unfinished turn."
            )
            st.exception(error)

    # -----------------------------------------------------
    # FINAL AUDIO
    # -----------------------------------------------------

    if st.session_state.get("final_audio"):

        st.divider()
        st.markdown(
            """
            <div class="studio-card">
                <h3>Your finished conversation</h3>
                <p>Preview the WAV and export the production MP3.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.metric(
            "Duration",
            f"{st.session_state['final_duration']:.1f} seconds",
        )

        st.audio(
            st.session_state["final_audio"],
            format="audio/wav",
        )

        st.download_button(
            "⬇️ Download final conversation (MP3)",
            data=st.session_state["final_mp3"],
            file_name="lenchos_studio_conversation.mp3",
            mime="audio/mpeg",
            use_container_width=True,
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()
st.caption("Lenchos Studio | Powered by Kyutai Pocket TTS")
