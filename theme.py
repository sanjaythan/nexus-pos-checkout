import streamlit as st
import cv2

def apply_kiosk_theme():
    st.markdown("""
        <style>
        @import url('https://googleapis.com');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: #0B0F19;
            color: #F3F4F6;
        }

        /* Hide default Streamlit hamburger, header & footer */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1320px;
        }

        /* Top Kiosk Navigation Header */
        .kiosk-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: linear-gradient(135deg, #111827 0%, #0F172A 100%);
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 16px 24px;
            margin-bottom: 20px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
        }
        .kiosk-brand {
            font-size: 1.35rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .kiosk-sub {
            font-size: 0.82rem;
            color: #94A3B8;
            margin-top: 2px;
        }
        .status-badge {
            background-color: rgba(16, 185, 129, 0.12);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.3);
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
        }

        /* Section Cards */
        .section-title {
            font-size: 0.95rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 10px;
        }

        /* Grand Total Highlight Box */
        .total-card {
            background: #111827;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 16px 20px;
            margin-top: 12px;
            margin-bottom: 14px;
        }
        .total-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.9rem;
            color: #9CA3AF;
            margin-bottom: 6px;
        }
        .grand-total-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            border-top: 1px solid #1F2937;
            padding-top: 10px;
            margin-top: 6px;
        }
        .grand-label {
            font-size: 1rem;
            font-weight: 600;
            color: #E5E7EB;
        }
        .grand-amount {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.65rem;
            font-weight: 700;
            color: #38BDF8;
        }

        /* Sleek Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: #111827;
            padding: 6px;
            border-radius: 10px;
            border: 1px solid #1E293B;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 7px;
            padding: 8px 18px;
            font-weight: 500;
            color: #94A3B8;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1E293B !important;
            color: #FFFFFF !important;
        }

        /* Primary & Secondary Buttons */
        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
            padding: 0.55rem 1rem;
            transition: all 0.15s ease;
        }
        </style>
    """, unsafe_allow_html=True)

def render_header(model_ready: bool):
    badge_text = "VISION ENGINE ACTIVE" if model_ready else "CALIBRATION REQUIRED"
    badge_style = "" if model_ready else "background:rgba(245,158,11,0.12);color:#FBBF24;border-color:rgba(245,158,11,0.3);"
    st.markdown(f"""
        <div class="kiosk-header">
            <div>
                <div class="kiosk-brand">NEXUS POS &bull; Autonomous Checkout Terminal</div>
                <div class="kiosk-sub">Few-Shot Visual Recognition &amp; Instant Digital Settlement</div>
            </div>
            <div class="status-badge" style="{badge_style}">&bull; {badge_text}</div>
        </div>
    """, unsafe_allow_html=True)

def draw_modern_reticle(frame, x1, y1, x2, y2, color_bgr, label_text):
    """Draws sleek corner brackets and a clean HUD pill instead of a heavy box."""
    corner_len = 28
    thickness = 3

    # Top-left
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color_bgr, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color_bgr, thickness)
    # Top-right
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color_bgr, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color_bgr, thickness)
    # Bottom-left
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color_bgr, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color_bgr, thickness)
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color_bgr, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color_bgr, thickness)

    # Dark translucent pill behind status text
    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    pill_x1 = max(10, x1)
    pill_y1 = max(10, y1 - th - 18)
    cv2.rectangle(frame, (pill_x1, pill_y1), (pill_x1 + tw + 18, pill_y1 + th + 12), (17, 24, 39), -1)
    cv2.rectangle(frame, (pill_x1, pill_y1), (pill_x1 + tw + 18, pill_y1 + th + 12), color_bgr, 1)
    cv2.putText(frame, label_text, (pill_x1 + 9, pill_y1 + th + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 2, cv2.LINE_AA)
def enforce_desktop_only():
    st.markdown("""
        <style>
        .mobile-blocker { display: none; }
        @media only screen and (max-width: 768px) {
            .block-container > div:not(:first-child) { display: none !important; }
            .mobile-blocker {
                display: block !important;
                background: #111827;
                border: 1px solid #374151;
                border-radius: 12px;
                padding: 32px 24px;
                text-align: center;
                margin-top: 40px;
                color: #F3F4F6;
            }
        }
        </style>
        <div class="mobile-blocker">
            <h3>DESKTOP TERMINAL REQUIRED</h3>
            <p style="color:#9CA3AF; font-size:0.9rem;">
                NEXUS POS optical checkout is restricted to laptop and desktop terminals.
                Please open this link on a computer with a webcam.
            </p>
        </div>
    """, unsafe_allow_html=True)
