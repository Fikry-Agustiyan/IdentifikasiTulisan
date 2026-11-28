import streamlit as st

BG = "#F4F7FB"
SURFACE = "#FFFFFF"
INK = "#181818"
BLUE_SOFT = "#93C5FD"
BLUE_DEEP = "#4E7AC7"
BLUE_PALE = "#DCEBFF"


def render_styles() -> None:
    st.markdown(
        f"""
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@500;600;700;800&display=swap" rel="stylesheet">
        <style>
        html, body, .stApp, h1, h2, h3, p, label, button {{
            font-family: 'Inter Tight', sans-serif;
            color: {INK};
        }}
        .stApp {{
            background-color: {BG};
        }}
        header[data-testid="stHeader"] {{
            background: {BG} !important;
        }}
        [data-testid="stMainBlockContainer"],
        .block-container {{
            max-width: 1120px;
            padding-top: 4.5rem !important;
            padding-bottom: 2.25rem;
        }}
        .nb-window {{
            background: {SURFACE};
            border: 2px solid {INK};
            box-shadow: 6px 6px 0px {INK};
            border-radius: 0px;
            margin-bottom: 1.5rem;
            max-width: 100%;
            box-sizing: border-box;
        }}
        .nb-window-bar {{
            background: {BLUE_SOFT};
            border-bottom: 2px solid {INK};
            padding: 0.45rem 0.9rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}
        .nb-window-label {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: {INK};
        }}
        .nb-window-controls {{
            display: flex;
            gap: 0.35rem;
            align-items: center;
        }}
        .nb-win-btn {{
            display: inline-block;
            width: 20px;
            height: 20px;
            background: {SURFACE};
            border: 2px solid {INK};
            box-sizing: border-box;
        }}
        .nb-window-body {{
            background: {SURFACE};
            padding: 1.1rem 1.25rem;
        }}
        .nb-title {{
            font-family: 'Inter Tight', sans-serif;
            font-weight: 800;
            font-size: clamp(1.65rem, 3vw, 2.35rem);
            line-height: 1.12;
            letter-spacing: -0.02em;
            color: {INK};
            margin: 0 0 0.45rem 0;
        }}
        .nb-title-mark {{
            box-shadow: inset 0 -0.3em 0 {BLUE_SOFT};
        }}
        .nb-subtitle {{
            font-size: 0.96rem;
            font-weight: 500;
            color: {INK};
            margin: 0;
        }}
        [data-testid="stFileUploader"],
        [data-testid="stCameraInput"] {{
            background: {SURFACE};
            border: 2px solid {INK};
            box-shadow: 4px 4px 0px {INK};
            border-radius: 0px;
            padding: 0.75rem;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background: {BG};
            border: none !important;
            border-radius: 0px !important;
            padding: 0.85rem;
        }}
        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {{
            border-radius: 0px !important;
            border: 2px solid {INK} !important;
            background: {SURFACE} !important;
            color: {INK} !important;
            font-weight: 700 !important;
            box-shadow: 2px 2px 0px {INK} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:hover {{
            background: {BLUE_PALE} !important;
        }}
        [data-testid="stFileChip"] {{
            border-radius: 0px !important;
        }}
        [data-testid="stFileChips"] button[aria-label="Add files"],
        [data-testid="stFileChips"] button[data-testid="stBaseButton-borderlessIcon"],
        [data-testid="stFileUploader"]:has([data-testid="stFileChip"]) button[aria-label="Add files"] {{
            display: none !important;
        }}
        [data-testid="stFileChipDeleteBtn"] button {{
            border: none !important;
            border-radius: 0px !important;
            box-shadow: none !important;
            background: transparent !important;
            color: {INK} !important;
            min-height: 28px !important;
            min-width: 28px !important;
            padding: 0.2rem !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
        }}
        [data-testid="stFileChipDeleteBtn"] button:hover {{
            background: {BLUE_PALE} !important;
            box-shadow: none !important;
            transform: none !important;
        }}
        [data-testid="stExpander"] {{
            background: {SURFACE} !important;
            border: 2px solid {INK} !important;
            border-radius: 0px !important;
            box-shadow: 4px 4px 0px {INK} !important;
        }}
        [data-testid="stExpander"] details {{
            background: {SURFACE} !important;
            border: none !important;
            border-radius: 0px !important;
            box-shadow: none !important;
        }}
        [data-testid="stExpander"] summary {{
            border-radius: 0px !important;
            border-bottom: none !important;
            font-weight: 700;
            color: {INK};
        }}
        [data-testid="stExpander"] summary:hover {{
            background: {BLUE_PALE};
            color: {INK};
        }}
        [data-testid="stExpanderDetails"] {{
            border-top: 1px solid {INK} !important;
            padding-top: 0.75rem !important;
        }}
        [data-testid="stButtonGroup"] > div {{
            border: 2px solid {INK} !important;
            border-radius: 0px !important;
            box-shadow: 3px 3px 0px {INK} !important;
            background: {SURFACE} !important;
            gap: 0 !important;
            min-height: 40px !important;
        }}
        [data-testid="stButtonGroup"] button {{
            min-height: 40px !important;
            border-radius: 0px !important;
            border: none !important;
            border-right: 2px solid {INK} !important;
            background: {SURFACE} !important;
            color: {INK} !important;
            font-weight: 700 !important;
            box-shadow: none !important;
        }}
        [data-testid="stButtonGroup"] button:last-child {{
            border-right: none !important;
        }}
        [data-testid="stButtonGroup"] button:hover {{
            background: {BLUE_PALE} !important;
            color: {INK} !important;
        }}
        [data-testid="stButtonGroup"] button[aria-checked="true"],
        [data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
        [data-testid="stButtonGroup"] [data-testid="stBaseButton-segmented_controlActive"] {{
            background: {BLUE_DEEP} !important;
            color: {SURFACE} !important;
        }}
        [data-testid="stButtonGroup"] button[aria-checked="true"] p,
        [data-testid="stButtonGroup"] button[aria-checked="true"] span,
        [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] p,
        [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] span,
        [data-testid="stButtonGroup"] [data-testid="stBaseButton-segmented_controlActive"] p,
        [data-testid="stButtonGroup"] [data-testid="stBaseButton-segmented_controlActive"] span {{
            color: {SURFACE} !important;
        }}
        [data-testid="stImage"] {{
            width: 100% !important;
            max-width: 100% !important;
            background: {SURFACE};
            border: 2px solid {INK};
            box-shadow: 4px 4px 0px {INK};
            border-radius: 0px;
            padding: 0.75rem;
            display: flex !important;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            margin-bottom: 0.75rem;
            box-sizing: border-box;
        }}
        [data-testid="stImageContainer"] {{
            width: 100% !important;
            display: flex !important;
            justify-content: center !important;
        }}
        [data-testid="stImage"] img {{
            max-height: 230px !important;
            width: auto !important;
            max-width: 100% !important;
            object-fit: contain !important;
            margin: 0 auto !important;
            display: block !important;
            border-radius: 0px !important;
        }}
        [data-testid="stHorizontalBlock"] [data-testid="stButton"] button {{
            min-height: 40px;
        }}
        [data-testid="stButton"] button {{
            min-height: 42px;
            border-radius: 0px;
            border: 2px solid {INK};
            background: {SURFACE};
            color: {INK};
            font-weight: 700;
            box-shadow: 4px 4px 0px {INK};
            transition: transform 0.08s ease, box-shadow 0.08s ease, background-color 0.08s ease;
        }}
        [data-testid="stButton"] button p,
        [data-testid="stButton"] button span,
        [data-testid="stButton"] button[kind="primary"] p,
        [data-testid="stButton"] button[kind="primary"] span {{
            font-weight: 700 !important;
        }}
        [data-testid="stButton"] button:not(:disabled):hover {{
            background: {BLUE_PALE};
            color: {INK};
            border-color: {INK};
            transform: translate(2px, 2px);
            box-shadow: 2px 2px 0px {INK};
        }}
        [data-testid="stButton"] button:not(:disabled):active {{
            transform: translate(4px, 4px);
            box-shadow: 0px 0px 0px {INK};
        }}
        [data-testid="stButton"] button[kind="primary"] {{
            background: {BLUE_SOFT};
            color: {INK};
            border: 2px solid {INK};
            box-shadow: 4px 4px 0px {INK};
        }}
        [data-testid="stButton"] button[kind="primary"]:disabled {{
            opacity: 0.55;
            cursor: not-allowed;
        }}
        [data-testid="stButton"] button[kind="primary"]:not(:disabled):hover {{
            background: {BLUE_DEEP};
            color: {SURFACE};
            border-color: {INK};
            transform: translate(2px, 2px);
            box-shadow: 2px 2px 0px {INK};
        }}
        [data-testid="stButton"] button[kind="primary"]:not(:disabled):hover p,
        [data-testid="stButton"] button[kind="primary"]:not(:disabled):hover span {{
            color: {SURFACE};
        }}
        [data-testid="stButton"] button[kind="primary"]:not(:disabled):active {{
            transform: translate(4px, 4px);
            box-shadow: 0px 0px 0px {INK};
        }}
        .nb-placeholder {{
            background: {SURFACE};
            border: 2px dashed {INK};
            box-shadow: none;
            border-radius: 0px;
            padding: 2rem 1.25rem;
            text-align: center;
            font-weight: 500;
            color: {INK};
        }}
        .nb-result-card {{
            background: {BLUE_SOFT};
            border: 2px solid {INK};
            box-shadow: 4px 4px 0px {INK};
            border-radius: 0px;
            padding: 1.25rem;
            margin-bottom: 1rem;
        }}
        .nb-result-card--warn {{
            background: {BLUE_DEEP};
            border: 2px solid {INK};
            box-shadow: 4px 4px 0px {INK};
            border-radius: 0px;
            padding: 1.25rem;
            margin-bottom: 1rem;
            color: {SURFACE};
        }}
        .nb-badge {{
            display: inline-block;
            background: {BLUE_DEEP};
            color: {SURFACE};
            border: 1.5px solid {INK};
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            padding: 0.2rem 0.55rem;
            margin-bottom: 0.5rem;
        }}
        .nb-result-card--warn .nb-badge {{
            background: {INK};
            color: {SURFACE};
        }}
        .nb-writer-id {{
            font-family: 'Inter Tight', sans-serif;
            font-size: 2.1rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.08;
            color: {INK};
            margin: 0.1rem 0 0.35rem 0;
        }}
        .nb-warn-title {{
            font-family: 'Inter Tight', sans-serif;
            font-size: 1.25rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.2;
            color: {SURFACE};
            margin: 0.1rem 0 0.35rem 0;
        }}
        .nb-conf {{
            font-size: 1rem;
            font-weight: 700;
            color: {INK};
            margin: 0;
        }}
        .nb-result-card--warn .nb-writer-id,
        .nb-result-card--warn .nb-conf,
        .nb-result-card--warn .nb-note {{
            color: {SURFACE};
        }}
        .nb-note {{
            font-size: 0.88rem;
            font-weight: 500;
            margin: 0.45rem 0 0 0;
        }}
        .st-key-nb_chart_card {{
            background: {SURFACE};
            border: 2px solid {INK};
            box-shadow: 4px 4px 0px {INK};
            border-radius: 0px;
            padding: 0.9rem 1rem 0.4rem 1rem;
        }}
        .st-key-nb_chart_card [data-testid="stCaptionContainer"],
        .st-key-nb_chart_card [data-testid="stCaptionContainer"] p {{
            color: {INK} !important;
            opacity: 1 !important;
            font-weight: 700 !important;
            font-size: 0.92rem !important;
            margin-bottom: 0.35rem !important;
        }}
        .nb-footer {{
            border-top: 2px solid {INK};
            padding-top: 0.75rem;
            margin-top: 1.5rem;
            font-size: 0.85rem;
            font-weight: 500;
            color: {INK};
        }}
        @media (max-width: 640px) {{
            [data-testid="stMainBlockContainer"],
            .block-container {{
                padding-top: 4.25rem !important;
                padding-left: 1.25rem !important;
                padding-right: 1.25rem !important;
                padding-bottom: 2.5rem !important;
            }}
            .nb-window {{
                box-shadow: 3px 3px 0px {INK};
            }}
            [data-testid="stFileUploader"],
            [data-testid="stCameraInput"],
            [data-testid="stExpander"],
            [data-testid="stImage"],
            [data-testid="stButton"] button,
            [data-testid="stButton"] button[kind="primary"],
            .nb-result-card,
            .nb-result-card--warn,
            .st-key-nb_chart_card {{
                box-shadow: 2px 2px 0px {INK} !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
