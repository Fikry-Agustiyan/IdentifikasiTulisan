import streamlit as st


FOREST = "#24513D"
FOREST_DARK = "#173B2C"
FOREST_SOFT = "#DDEBE1"
INK = "#1D2B24"
MUTED = "#64736A"
LINE = "#D4E0D7"
PAPER = "#FFFFFF"
GROUND = "#F2F7F2"


def render_styles() -> None:
    st.markdown(
        f"""
        <style>
        :root {{
            --forest: {FOREST};
            --forest-dark: {FOREST_DARK};
            --forest-soft: {FOREST_SOFT};
            --ink: {INK};
            --muted: {MUTED};
            --line: {LINE};
            --paper: {PAPER};
            --ground: {GROUND};
        }}
        html, body, [class*="css"] {{
            color: var(--ink);
        }}
        .stApp {{
            background:
                radial-gradient(circle at 50% -10%, #ffffff 0, transparent 38rem),
                var(--ground);
        }}
        [data-testid="stHeader"] {{
            background: transparent;
        }}
        [data-testid="stToolbar"] {{
            display: none;
        }}
        .block-container {{
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 2rem;
        }}
        .hero {{
            max-width: 820px;
            margin: 0 auto 2rem;
            padding: 2.25rem 1.5rem 1.75rem;
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
            border: 1px solid var(--line);
            border-radius: 20px;
            background: rgba(255, 255, 255, 0.78);
            box-shadow: 0 16px 42px rgba(23, 59, 44, 0.08);
        }}
        .app-eyebrow {{
            text-transform: uppercase;
            letter-spacing: 0.16em;
            font-size: 0.72rem;
            font-weight: 700;
            color: var(--forest);
            margin: 0 0 0.65rem;
        }}
        .app-title {{
            font-family: Georgia, "Times New Roman", serif;
            font-size: clamp(2.25rem, 5vw, 4.25rem);
            line-height: 0.98;
            letter-spacing: -0.045em;
            max-width: 760px;
            margin: 0 auto;
            color: var(--forest-dark);
        }}
        .app-deck {{
            max-width: 620px;
            color: var(--muted);
            margin: 1rem auto 1.35rem;
            font-size: 1rem;
        }}
        .model-line {{
            display: flex;
            width: 100%;
            gap: 0.5rem;
            flex-wrap: wrap;
            justify-content: center;
        }}
        .model-line span {{
            border: 1px solid #BBD2C1;
            background: var(--forest-soft);
            color: var(--forest-dark);
            border-radius: 999px;
            padding: 0.38rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .section-rule {{
            height: 1px;
            background: var(--line);
            margin: 0 0 1.5rem;
        }}
        [data-testid="stFileUploader"] {{
            background: rgba(255, 255, 255, 0.74);
            border: 1px dashed #AFC7B5;
            border-radius: 14px;
            padding: 0.45rem;
        }}
        [data-testid="stFileUploader"] button[aria-label="Add files"] {{
            display: none;
        }}
        [data-testid="stImage"] img {{
            border-radius: 12px;
        }}
        [data-testid="stButton"] button {{
            min-height: 44px;
            border-radius: 10px;
            border-color: #B5CCBB;
        }}
        [data-testid="stButton"] button[kind="primary"] {{
            background: var(--forest);
            border-color: var(--forest);
        }}
        [data-testid="stButton"] button[kind="primary"]:hover {{
            background: var(--forest-dark);
            border-color: var(--forest-dark);
        }}
        [data-testid="stMetric"] {{
            background: #F7FBF7;
            border: 1px solid var(--line);
            border-radius: 12px;
            padding: 1rem;
        }}
        [data-testid="stAlert"] {{
            border-radius: 12px;
        }}
        [data-testid="stAlertContentWarning"] {{
            border: 1px solid #D9C08B;
            border-radius: 12px;
        }}
        [data-testid="stAlertContentError"] {{
            border: 1px solid #D8A5A5;
            border-radius: 12px;
        }}
        [data-testid="stContainer"] {{
            border-radius: 14px;
        }}
        @media (max-width: 640px) {{
            .block-container {{
                padding-left: 1rem;
                padding-right: 1rem;
            }}
            .hero {{
                padding: 1.75rem 1rem 1.4rem;
            }}
            .app-title {{
                font-size: 2.4rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
