import streamlit as st
from backend.llm_search_rag import entry
from utils.testcases import get_testcases
from typing import Callable

# ---------- Page Config ----------
st.set_page_config(
    page_title="Pitch Perfect",
    page_icon="🚀",
    layout="centered",
)

# ---------------- Custom Errors ----------------
class PitchInputError(Exception):
    """User-facing validation errors."""
    pass

class ModelBackendError(Exception):
    """Non-user-facing errors (timeouts, bad API key, etc.)."""
    pass

# ---------------- Demo Presets ----------------
PRESETS = {
    "ArtisanLoop": get_testcases("artisanloop"),
    "ComplyAI": get_testcases("complyai"),
    "KinConnect": get_testcases("kinconnect")
}

# ---------------- Session State ----------------
if "pitch" not in st.session_state:
    st.session_state.pitch = ""
if "audience" not in st.session_state:
    st.session_state.audience = "vc"
if "busy" not in st.session_state:
    st.session_state.busy = False
if "result" not in st.session_state:
    st.session_state.result = None

# ---------------- Header ----------------
st.title("🚀 Pitch Perfect")
st.caption("Paste your pitch → get an improved version + missing-content guidance. One click, no chat needed.")
st.markdown("---")

# ---------------- Preset Buttons ----------------
st.subheader("Try Sample Pitches")

cols_one = st.columns([1.5, 1.5, 1.5, 4], gap="small")  # 👈 last col = filler space
for i, (name, text) in enumerate(PRESETS.items()):
    def _load_preset(t=text):
        st.session_state.pitch = t
    cols_one[i].button(name, on_click=_load_preset, key=f"preset-{name}", use_container_width=True)

st.markdown("")

# ---------------- Input Pitch and Audience----------------
st.subheader("Your Pitch")


AUDIENCE_MAP = {
    "Venture Capitalists (VC)": "VC",
    "Social Impact / Nonprofit": "Social Impact",
    "Accelerator Program": "Accelerator"
}
selected_label = st.selectbox(
    "Target Audience",
    list(AUDIENCE_MAP.keys())
)
st.session_state.audience = AUDIENCE_MAP[selected_label]

st.text_area(
    "Paste or edit your pitch here:",
    key="pitch",
    height=200,
    placeholder="Describe your product, problem, who it's for, traction/metrics, and business model..."
)


# ---------------- Core Logic ----------------
def generate_pitch_feedback(pitch_text: str, audience: str, on_update: Callable[[str, str], None] = None) -> str:
    # -------- Validation (user-facing errors) --------
    if not pitch_text or not pitch_text.strip():
        raise PitchInputError("Your pitch is empty. Please paste some content.")
    if not audience or not audience.strip():
        raise PitchInputError("Please select your target audience.")
    if len(pitch_text.strip()) < 40:
        raise PitchInputError("Your pitch is too short. Add a few sentences so I can meaningfully improve it.")
    if len(pitch_text) > 6000:
        raise PitchInputError("Your pitch is too long (>6000 chars). Trim it down and try again.")
    
    markdown_result = entry(pitch_text, audience, on_update)
    return markdown_result

# ---------------- Generate Button ----------------
cols_two = st.columns([3, 2, 5], gap="small")  # 👈 last col = filler space
run = cols_two[0].button("Generate Improved Pitch", key="btn-generate", use_container_width=True, disabled=st.session_state.get("busy", False))
def _clear():
    st.session_state.pitch = ""
    st.session_state.busy = False
    st.session_state.result = None
cols_two[1].button("Clear", on_click=_clear, key="btn-clear")

result_ph = st.empty()

# Start job: clear old result *now*, then lock UI and rerun
if run and not st.session_state.busy:
    result_ph.empty()                 # 👈 clears old result immediately (no flicker)
    st.session_state.result = None    # reset stored result
    st.session_state.busy = True      # disable button
    st.rerun()

# Loading flow
if st.session_state.busy:
    try:
        st.markdown("")
        status_ph = st.empty()
        with status_ph.status("Improving your pitch...", expanded=True) as status:
            log_box = st.container()

            def on_update(step: str, details: str):
                status.update(label=step)
                with log_box:
                    st.write(details)

            # ---- your backend call ----
            result = generate_pitch_feedback(
                st.session_state.pitch,
                st.session_state.audience,
                on_update
            )

            st.session_state.result = result

        status_ph.empty()
    except PitchInputError as e:
        status_ph.empty()
        st.error(f"⚠️ {e}")
    except ModelBackendError as e:
        status_ph.empty()
        st.error("Our engine hit a temporary issue. Please try again in a moment.")
        with st.expander("Technical details"):
            st.code(str(e))
    except Exception as e:
        status_ph.empty()
        st.error("Something unexpected happened.")
        with st.expander("Error details"):
            st.exception(e)
    finally:
        st.session_state.busy = False
        st.rerun()

# Render result only when not busy
if (not st.session_state.busy) and (st.session_state.result is not None):
    result_ph.markdown("---\n" + st.session_state.result)
