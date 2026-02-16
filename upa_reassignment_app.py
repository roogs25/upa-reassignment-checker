import re
import streamlit as st
import pandas as pd
from dateutil import parser
from PIL import Image

# ----------------------------
# Optional OCR support
# ----------------------------
OCR_AVAILABLE = False
try:
    import pytesseract  # type: ignore
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False


# ----------------------------
# Helpers
# ----------------------------

def safe_parse_dt(s: str):
    s = (s or "").strip()
    if not s:
        return pd.NaT
    try:
        return parser.parse(s, fuzzy=True)
    except Exception:
        return pd.NaT

def normalize_airport(s: str) -> str:
    return (s or "").strip().upper()

def normalize_flight(s: str) -> str:
    return (s or "").strip().upper()

def ocr_image_to_text(img: Image.Image) -> str:
    if not OCR_AVAILABLE:
        return ""
    # light preprocessing can be added later
    return pytesseract.image_to_string(img)

# ----------------------------
# Parsing: Trip text (from Live Text / OCR)
# ----------------------------

TRIP_ID_RE = re.compile(r"\b([A-Z]?\d{3,5}[A-Z]?)\b")   # e.g., D5347B, 5347B
DATE_RE = re.compile(r"\b(\d{1,2}\s*[A-Z][a-z]{2}\b|\d{1,2}[A-Z][a-z]{2}\b|\d{1,2}/\d{1,2}(/\d{2,4})?)", re.IGNORECASE)
# Leg line patterns seen in many schedule displays:
# - "UA2149 DEN SMF 0811 1036"
# - "UA 2149 DEN-SMF 08:11 10:36"
# - Sometimes includes "A" prefix for actual; we ignore that by stripping non-digits for time
LEG_RE = re.compile(
    r"\b(?P<flight>(UA|UAE|UAL)?\s*\d{2,5})\b.*?"
    r"\b(?P<dep>[A-Z]{3})\b\W+"
    r"\b(?P<arr>[A-Z]{3})\b.*?"
    r"(?P<t1>\b[A]?\d{1,2}[:.]?\d{2}\b)\s+"
    r"(?P<t2>\b[A]?\d{1,2}[:.]?\d{2}\b)",
    re.IGNORECASE
)

def parse_trip_text(raw: str, default_year: int = 2026) -> dict:
    """
    Parses trip detail text (pasted Live Text or OCR result) into legs.
    Output:
      - trip_id (best guess)
      - legs dataframe with: leg_seq, flight_num, dep, arr, sched_dep_time, sched_arr_time (times only), duty_day_label
    Notes:
      - This is intentionally flexible. It extracts what it can and lets you review/edit.
    """
    text = (raw or "").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    # Trip ID: pick the first token that looks like D#### or #### with optional suffix
    trip_id = ""
    for ln in lines[:20]:
        m = re.search(r"\bD\d{3,5}[A-Z]?\b", ln.upper())
        if m:
            trip_id = m.group(0)
            break
    if not trip_id:
        # fallback: any 4-5 digit token
        for ln in lines[:20]:
            m = re.search(r"\b\d{4,5}[A-Z]?\b", ln.upper())
            if m:
                trip_id = "D" + m.group(0)
                break

    # Duty day: we’ll label by date tokens encountered while scanning
    duty_label = ""
    legs = []
    leg_seq = 0

    for ln in lines:
        # update duty label if line has date token
        dm = DATE_RE.search(ln)
        if dm:
            duty_label = dm.group(0)

        lm = LEG_RE.search(ln)
        if lm:
            leg_seq += 1
            flight = normalize_flight(lm.group("flight").replace(" ", ""))
            dep = normalize_airport(lm.group("dep"))
            arr = normalize_airport(lm.group("arr"))

            t1 = re.sub(r"[^0-9:]", "", lm.group("t1").replace(".", ":"))
            t2 = re.sub(r"[^0-9:]", "", lm.group("t2").replace(".", ":"))

            # Keep times as strings (safer). You can enrich later.
            legs.append({
                "trip_id": trip_id,
                "duty_label": duty_label,
                "leg_seq": leg_seq,
                "flight_num": flight,
                "dep": dep,
                "arr": arr,
                "sched_dep_time": t1,
                "sched_arr_time": t2,
            })

    df = pd.DataFrame(legs)

    # If we found nothing, return empty with trip_id guess
    if df.empty:
        df = pd.DataFrame(columns=[
            "trip_id","duty_label","leg_seq","flight_num","dep","arr","sched_dep_time","sched_arr_time"
        ])

    return {"trip_id": trip_id, "legs": df}

# ----------------------------
# Parsing: CCS Pay/Detail event log (your pasted text)
# ----------------------------

def parse_ccs_event_log(raw: str) -> pd.DataFrame:
    """
    Parses pasted CCS 'Pay/Code/Detail ... Updated Date Updated Time' log text.
    Pulls rows like:
      210126 190126 D5347 077 MODIFY PAIRING U413659 200126 0808
    """
    if not raw or not raw.strip():
        return pd.DataFrame(columns=["item","code","detail","scheduler","updated_dt","to_date","from_date"])

    s = (raw or "").replace("\u00a0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    joined = " | ".join(lines)

    pat = re.compile(
        r"(?P<to>\d{6})\s+(?P<from>\d{6})\s+"
        r"(?P<item>[A-Z0-9]{3,10})\s+"
        r"(?P<code>\d{3})\s+"
        r"(?P<detail>[A-Z0-9/ \-\(\)]+?)\s+"
        r"(?P<scheduler>[A-Z0-9]{4,10})\s+"
        r"(?P<udate>\d{6})\s+(?P<utime>\d{3,4})"
    )

    rows = []
    for m in pat.finditer(joined):
        to_ = m.group("to")
        fr_ = m.group("from")
        item = m.group("item").upper()
        code = m.group("code")
        detail = m.group("detail").strip().upper()
        scheduler = m.group("scheduler").upper()
        udate = m.group("udate")
        utime = m.group("utime").zfill(4)

        # Your log looks like DDMMYY (e.g., 200126 = 20 Jan 26)
        updated_dt = parser.parse(f"{udate} {utime}", dayfirst=True)

        rows.append({
            "to_date": to_,
            "from_date": fr_,
            "item": item,
            "code": code,
            "detail": detail,
            "scheduler": scheduler,
            "updated_dt": updated_dt
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["tag_open_trade"] = df["detail"].str.contains("OPEN TRADE", na=False)
    df["tag_pickup_open"] = df["detail"].str.contains(r"P/UP F/OPEN|P/UP F/OPN", na=False)
    df["tag_modify_pairing"] = df["detail"].str.contains("MODIFY PAIRING", na=False)
    df["tag_system_drop"] = df["detail"].str.contains("SYSTEM DROP", na=False)
    return df

def log_signals_for_trip(trip_id: str, events: pd.DataFrame) -> dict:
    if events is None or events.empty or not trip_id:
        return {"log_change_time": pd.NaT, "open_signal": False, "notes": []}

    # match trip_id and variants like D5347A/B/C
    e = events[events["item"].str.startswith(trip_id, na=False)]
    if e.empty:
        return {"log_change_time": pd.NaT, "open_signal": False, "notes": []}

    log_change_time = e["updated_dt"].max()
    open_signal = bool(e["tag_open_trade"].any() or e["tag_pickup_open"].any())
    notes = []
    for _, r in e.sort_values("updated_dt").tail(8).iterrows():
        notes.append(f"{r['updated_dt']:%Y-%m-%d %H:%M}  {r['item']}  {r['code']}  {r['detail']}  ({r['scheduler']})")
    return {"log_change_time": log_change_time, "open_signal": open_signal, "notes": notes}

# ----------------------------
# Diff + Classification (20-F vs 20-I)
# ----------------------------

def build_sig(df: pd.DataFrame) -> pd.Series:
    return (df["flight_num"].astype(str).str.upper().str.strip() + "|" +
            df["dep"].astype(str).str.upper().str.strip() + "-" +
            df["arr"].astype(str).str.upper().str.strip())

def classify(b: pd.DataFrame, m: pd.DataFrame, trip_id: str, log_info: dict) -> dict:
    reasons = []
    warnings = []

    if b.empty and m.empty:
        return {"bucket": "Unknown", "likely": "No legs parsed", "confidence": "Low", "reasons": ["No schedule legs detected."], "warnings": []}

    # Structural comparison
    b2 = b.copy()
    m2 = m.copy()
    if not b2.empty:
        b2["sig"] = build_sig(b2)
    if not m2.empty:
        m2["sig"] = build_sig(m2)

    removed = sorted(list(set(b2.get("sig", pd.Series(dtype=str))) - set(m2.get("sig", pd.Series(dtype=str)))))
    added = sorted(list(set(m2.get("sig", pd.Series(dtype=str))) - set(b2.get("sig", pd.Series(dtype=str)))))

    # Originating leg change (first parsed leg)
    origin_changed = False
    if not b2.empty and not m2.empty:
        b0 = b2.sort_values("leg_seq").iloc[0]
        m0 = m2.sort_values("leg_seq").iloc[0]
        origin_changed = (b0["flight_num"], b0["dep"], b0["arr"]) != (m0["flight_num"], m0["dep"], m0["arr"])

    # Airport-pair change on same flight number (stronger 20-F-12 style signal)
    pair_changed_same_flt = False
    pair_examples = []
    if not b2.empty and not m2.empty:
        b_map = b2.groupby("flight_num")[["dep","arr"]].apply(lambda x: set(map(tuple, x.values))).to_dict()
        m_map = m2.groupby("flight_num")[["dep","arr"]].apply(lambda x: set(map(tuple, x.values))).to_dict()
        for flt, b_pairs in b_map.items():
            if flt in m_map:
                if not (b_pairs & m_map[flt]):
                    pair_changed_same_flt = True
                    pair_examples.append(f"{flt}: {sorted(list(b_pairs))} → {sorted(list(m_map[flt]))}")

    # Evidence scoring
    score_f = 0
    score_i = 0

    if pair_changed_same_flt:
        score_f += 4
        reasons.append("Same flight number appears but airport pair changed (loss-of-flying style indicator).")
        reasons.extend(pair_examples[:2])

    if (len(removed) + len(added)) > 0 and not pair_changed_same_flt:
        score_i += 4
        reasons.append("Legs were replaced/rebuilt (removed/added).")
        if removed:
            reasons.append("Removed: " + ", ".join(removed[:6]) + (" ..." if len(removed) > 6 else ""))
        if added:
            reasons.append("Added: " + ", ".join(added[:6]) + (" ..." if len(added) > 6 else ""))

    if origin_changed:
        score_i += 2
        reasons.append("Originating leg changed between baseline and modified trip (often aligns with 20-I Step Five change-to-originating-leg).")
    else:
        score_i += 1
        reasons.append("Originating leg did not change (leans 20-I-9-a if reassignment).")

    # Log signals (optional)
    if log_info.get("open_signal"):
        score_i += 2
        reasons.append("CCS log shows Open Trade / Pickup-for-Open signals (supports 20-I framework).")

    if pd.notna(log_info.get("log_change_time", pd.NaT)):
        reasons.append(f"CCS log last change time: {log_info['log_change_time']:%Y-%m-%d %H:%M}")

    # Decide bucket
    if score_f >= score_i + 3:
        bucket = "20-F"
        likely = "20-F-12 [LIKELY]" if pair_changed_same_flt else "20-F (loss-of-flying driven) [LIKELY]"
        conf = "High" if score_f >= 7 else "Medium"
    elif score_i >= score_f + 3:
        bucket = "20-I"
        if origin_changed:
            likely = "20-I Step Five: 20-I-9-b (Change to originating leg) [LIKELY]"
        else:
            likely = "20-I Step Five: 20-I-9-a (No change to originating leg) [LIKELY]"
        conf = "High" if score_i >= 6 else "Medium"
    else:
        bucket = "20-I" if score_i >= score_f else "20-F"
        likely = "Mixed signals (lean) — add log/timing/status for higher confidence"
        conf = "Low"

    return {
        "bucket": bucket,
        "likely": likely,
        "confidence": conf,
        "reasons": reasons,
        "warnings": warnings,
        "removed": removed,
        "added": added,
        "origin_changed": origin_changed,
        "pair_changed_same_flt": pair_changed_same_flt
    }

# ----------------------------
# UI
# ----------------------------

st.set_page_config(page_title="UPA Reassignment Checker", layout="wide")
st.title("UPA Reassignment Checker (Screenshots / Live Text → 20-F vs 20-I)")
st.caption("Best results: use iOS Live Text to copy schedule text from screenshots and paste it here. CCS Pay/Detail log paste is optional but improves confidence.")

with st.expander("Recommended workflow (fast + accurate)"):
    st.markdown(
        """
1. Open your screenshot on iPhone/iPad → tap **Live Text** → **Copy All Text**  
2. Paste into **Baseline Trip Text** and **Modified Trip Text** below  
3. (Optional) Paste your **CCS Pay/Detail event log** text to add timestamps + “open trade/pickup/modify pairing” signals  
4. Review parsed legs, edit if needed, then view classification.
        """
    )

colA, colB = st.columns(2)

with colA:
    st.subheader("Baseline Trip Text")
    baseline_text = st.text_area("Paste baseline trip text here", height=220)

    st.markdown("**Optional:** upload baseline screenshot(s) for OCR (only if OCR installed)")
    base_imgs = st.file_uploader("Baseline screenshots", type=["png","jpg","jpeg"], accept_multiple_files=True, key="base_imgs")

with colB:
    st.subheader("Modified Trip Text")
    modified_text = st.text_area("Paste modified trip text here", height=220)

    st.markdown("**Optional:** upload modified screenshot(s) for OCR (only if OCR installed)")
    mod_imgs = st.file_uploader("Modified screenshots", type=["png","jpg","jpeg"], accept_multiple_files=True, key="mod_imgs")

st.subheader("Optional: CCS Pay/Detail Event Log")
ccs_log = st.text_area("Paste CCS log text (like you shared). Helps identify Open Trade/Pickup/Modify Pairing + change timestamp.", height=180)

if st.button("Parse + Compare"):
    # If user uploaded images and provided no text, try OCR
    if (not baseline_text.strip()) and base_imgs:
        if OCR_AVAILABLE:
            ocr_chunks = []
            for f in base_imgs:
                img = Image.open(f)
                ocr_chunks.append(ocr_image_to_text(img))
            baseline_text = "\n".join(ocr_chunks)
            st.info("Baseline text generated from OCR.")
        else:
            st.warning("OCR not available. Install pytesseract + tesseract, or paste iOS Live Text instead.")

    if (not modified_text.strip()) and mod_imgs:
        if OCR_AVAILABLE:
            ocr_chunks = []
            for f in mod_imgs:
                img = Image.open(f)
                ocr_chunks.append(ocr_image_to_text(img))
            modified_text = "\n".join(ocr_chunks)
            st.info("Modified text generated from OCR.")
        else:
            st.warning("OCR not available. Install pytesseract + tesseract, or paste iOS Live Text instead.")

    base_parsed = parse_trip_text(baseline_text)
    mod_parsed = parse_trip_text(modified_text)

    # Determine trip_id (prefer modified, fall back to baseline)
    trip_id = mod_parsed.get("trip_id") or base_parsed.get("trip_id") or ""
    if not trip_id:
        trip_id = st.text_input("Could not detect trip id. Enter it manually (e.g., D5347):", value="")

    st.markdown("---")
    st.subheader("Parsed Legs (review/edit)")
    left, right = st.columns(2)

    with left:
        st.markdown("### Baseline legs")
        base_df = base_parsed["legs"]
        base_df_edit = st.data_editor(base_df, num_rows="dynamic", use_container_width=True, key="base_editor")

    with right:
        st.markdown("### Modified legs")
        mod_df = mod_parsed["legs"]
        mod_df_edit = st.data_editor(mod_df, num_rows="dynamic", use_container_width=True, key="mod_editor")

    st.markdown("---")
    events_df = parse_ccs_event_log(ccs_log)
    log_info = log_signals_for_trip(trip_id, events_df) if trip_id else {"log_change_time": pd.NaT, "open_signal": False, "notes": []}

    result = classify(base_df_edit, mod_df_edit, trip_id, log_info)

    st.subheader("Classification Result")
    st.markdown(f"**Trip:** `{trip_id or '(unknown)'}`")
    st.markdown(f"**Bucket:** `{result['bucket']}`")
    st.markdown(f"**Likely section:** **{result['likely']}**")
    st.markdown(f"**Confidence:** **{result['confidence']}**")

    if result["warnings"]:
        st.warning("\n".join(result["warnings"]))

    st.markdown("### Why this result")
    for r in result["reasons"]:
        st.write(f"- {r}")

    st.markdown("### Changes detected")
    st.write(f"**Origin changed:** {result['origin_changed']}")
    st.write(f"**Airport-pair change on same flight #:** {result['pair_changed_same_flt']}")
    st.write("**Removed legs (sig):**", result["removed"] if result["removed"] else "None")
    st.write("**Added legs (sig):**", result["added"] if result["added"] else "None")

    if not events_df.empty:
        st.markdown("### CCS Log signals (for this trip)")
        if log_info["notes"]:
            st.code("\n".join(log_info["notes"]), language="text")
        else:
            st.info("No CCS log rows matched this trip id prefix.")
