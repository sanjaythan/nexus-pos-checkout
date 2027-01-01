import streamlit as st
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import pandas as pd
import time
import os
import hashlib
import random
import threading
import av
from datetime import datetime
from PIL import Image
import qrcode
from io import BytesIO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
from theme import apply_kiosk_theme, render_header, draw_modern_reticle, enforce_desktop_only
torch.set_num_threads(1)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

st.set_page_config(page_title="NEXUS POS | Cloud Terminal", layout="wide")
apply_kiosk_theme()
enforce_desktop_only()

MODEL_FILE = "retail_model.pt"
MERCHANT_UPI_ID = "t.sanjay2008@okhdfcbank"
MERCHANT_NAME = "NEXUS Retail Terminal"
stun_host = chr(46).join(["stun", "l", "google", "com"])
turn_host = chr(46).join(["openrelay", "metered", "ca"])

RTC_CONFIG = {
    "iceServers": [
        {"urls": [f"stun:{stun_host}:19302"]},
        {
            "urls": [f"turn:{turn_host}:80", f"turn:{turn_host}:443", f"turn:{turn_host}:443?transport=tcp"],
            "username": "openrelayproject",
            "credential": "openrelayproject",
        },
    ]
}





# 4 Authorized Store Admins (SHA-256 Hashed Passwords Only)
AUTHORIZED_ADMINS = {
    "sanjay": "5e58e6d05e69e2e92447f60c9471fc5bae1aa0ba50b26ce4148e68599f8a6b11",
    "admin2": "291caf06e3e26dca34aa82090c5df03446a56b211e7b828c59fdd7307213b214",
    "admin3": "cdc79f4793a0e692352a3c459fc898a36d9e871c330aa610f2147ab59c8f3c10",
    "admin4": "4b7afac7c68b614f83944a62233f21183a4935840de034b4e73a8e770dfffdfc",
}

def verify_admin(username: str, password: str) -> bool:
    clean_user = username.strip().lower()
    if not clean_user or not password or clean_user not in AUTHORIZED_ADMINS:
        return False
    return hashlib.sha256(password.encode("utf-8")).hexdigest() == AUTHORIZED_ADMINS[clean_user]

@st.cache_resource
def load_backbone():
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier = nn.Identity()
    model.eval()
    return model, weights.transforms()

backbone, preprocess = load_backbone()

def build_head(num_classes):
    return nn.Sequential(
        nn.Linear(576, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, num_classes)
    )

def save_state_to_disk():
    torch.save({
        "samples": st.session_state.samples,
        "prices": st.session_state.prices,
        "class_names": st.session_state.class_names,
        "head_state": st.session_state.classifier.state_dict() if st.session_state.classifier else None
    }, MODEL_FILE)

def load_state_from_disk():
    if os.path.exists(MODEL_FILE):
        data = torch.load(MODEL_FILE, weights_only=False)
        st.session_state.samples = data.get("samples", {})
        st.session_state.prices = data.get("prices", {})
        st.session_state.class_names = data.get("class_names", [])
        if data.get("head_state") is not None and len(st.session_state.class_names) >= 2:
            head = build_head(len(st.session_state.class_names))
            head.load_state_dict(data["head_state"])
            head.eval()
            st.session_state.classifier = head

if "initialized" not in st.session_state:
    st.session_state.samples = {}
    st.session_state.prices = {}
    st.session_state.class_names = []
    st.session_state.classifier = None
    st.session_state.cart = {}
    st.session_state.checkout_stage = "scanning"
    st.session_state.last_receipt = None
    st.session_state.admin_logged_in = False
    st.session_state.active_admin = None
    load_state_from_disk()
    st.session_state.initialized = True

render_header(st.session_state.classifier is not None)

def extract_features(crop_bgr):
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    tensor = preprocess(Image.fromarray(rgb)).unsqueeze(0)
    with torch.no_grad():
        feat = backbone(tensor).squeeze(0)
    return feat / (feat.norm() + 1e-8)

def train_custom_head():
    X_list, y_list = [], []
    names = list(st.session_state.samples.keys())
    for idx, name in enumerate(names):
        for feat in st.session_state.samples[name]:
            X_list.append(feat)
            y_list.append(idx)

    X, y = torch.stack(X_list), torch.tensor(y_list, dtype=torch.long)
    head = build_head(len(names))
    optimizer = optim.Adam(head.parameters(), lr=0.005)
    criterion = nn.CrossEntropyLoss()

    head.train()
    for _ in range(90):
        optimizer.zero_grad()
        loss = criterion(head(X), y)
        loss.backward()
        optimizer.step()

    head.eval()
    st.session_state.classifier = head
    st.session_state.class_names = names
    save_state_to_disk()

def generate_upi_qr(vpa, name, amount):
    upi_uri = f"upi://pay?pa={vpa}&pn={name.replace(' ', '%20')}&am={amount:.2f}&cu=INR"
    qr = qrcode.QRCode(version=1, box_size=8, border=2)
    qr.add_data(upi_uri)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0F172A", back_color="#FFFFFF")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def finalize_order(payment_method):
    now = datetime.now()
    inv_id = f"INV-{now.strftime('%Y%m%d')}-{random.randint(1000, 9999)}"
    items_snapshot, subtotal = [], 0.0

    for name, info in st.session_state.cart.items():
        line_total = info["price"] * info["qty"]
        subtotal += line_total
        items_snapshot.append({"Product": name, "Qty": info["qty"], "Rate": info["price"], "Amount": line_total})

    gst = subtotal * 0.05
    grand_total = subtotal + gst

    lines = [
        "==========================================",
        "           NEXUS RETAIL TERMINAL          ",
        "       Katpadi, Vellore, Tamil Nadu       ",
        "==========================================",
        f"Invoice No : {inv_id}",
        f"Date/Time  : {now.strftime('%d-%b-%Y %I:%M %p')}",
        f"Settlement : {payment_method}",
        "------------------------------------------",
        f"{'Item':<18} {'Qty':>4} {'Rate':>7} {'Total':>8}",
        "------------------------------------------"
    ]
    for it in items_snapshot:
        lines.append(f"{it['Product'][:18]:<18} {it['Qty']:>4} {it['Rate']:>7.2f} {it['Amount']:>8.2f}")
    lines.extend([
        "------------------------------------------",
        f"Subtotal                  : Rs. {subtotal:>8.2f}",
        f"GST (5%)                  : Rs. {gst:>8.2f}",
        f"GRAND TOTAL               : Rs. {grand_total:>8.2f}",
        "==========================================",
        "       Thank you for shopping with us     ",
        "=========================================="
    ])

    st.session_state.last_receipt = {
        "invoice_id": inv_id,
        "timestamp": now.strftime("%d-%b-%Y %I:%M %p"),
        "payment_method": payment_method,
        "items": items_snapshot,
        "subtotal": subtotal,
        "gst": gst,
        "grand_total": grand_total,
        "text_receipt": "\n".join(lines)
    }
    st.session_state.cart = {}
    st.session_state.checkout_stage = "receipt"

# --- WEBRTC VIDEO PROCESSORS ---
class CheckoutVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.classifier = None
        self.class_names = []
        self.conf_thresh = 0.85
        self.scanned_events = []
        self.last_added = None
        self.hold_counter = 0
        self.cooldown_until = 0

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        h, w, _ = img.shape
        x1, y1, x2, y2 = w//2 - 130, h//2 - 130, w//2 + 130, h//2 + 130
        roi = img[y1:y2, x1:x2]

        color_bgr, status_text = (148, 163, 184), "UNCALIBRATED"
        if self.classifier is not None and len(self.class_names) >= 2:
            feat = extract_features(roi).unsqueeze(0)
            with torch.no_grad():
                probs = torch.softmax(self.classifier(feat), dim=1).squeeze()
                conf, pred_idx = torch.max(probs, dim=0)
                pred_name, conf_val = self.class_names[pred_idx.item()], conf.item()

            if pred_name == "Background" or conf_val < self.conf_thresh:
                self.hold_counter, self.last_added = 0, None
                color_bgr, status_text = (148, 163, 184), "READY TO SCAN"
            else:
                color_bgr = (52, 211, 153)
                status_text = f"{pred_name.upper()}  {conf_val*100:.0f}%"
                self.hold_counter = self.hold_counter + 1 if pred_name == self.last_added else 1
                self.last_added = pred_name

                if self.hold_counter == 8 and time.time() > self.cooldown_until:
                    self.cooldown_until = time.time() + 2.5
                    with self.lock:
                        self.scanned_events.append(pred_name)

        draw_modern_reticle(img, x1, y1, x2, y2, color_bgr, status_text)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

class AdminVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.capture_remaining = 0
        self.target_name = ""
        self.captured_tensors = []

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        h, w, _ = img.shape
        x1, y1, x2, y2 = w//2 - 130, h//2 - 130, w//2 + 130, h//2 + 130

        with self.lock:
            if self.capture_remaining > 0:
                feat = extract_features(img[y1:y2, x1:x2])
                self.captured_tensors.append(feat)
                self.capture_remaining -= 1
                draw_modern_reticle(img, x1, y1, x2, y2, (232, 121, 249),
                                    f"SAMPLING {self.target_name.upper()} [{15 - self.capture_remaining}/15]")
            else:
                draw_modern_reticle(img, x1, y1, x2, y2, (56, 189, 248), "ALIGN SKU IN RETICLE")

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- UI TABS ---
tab_checkout, tab_admin = st.tabs(["Self-Checkout Terminal", "Catalog & Model Management"])

with tab_admin:
    if not st.session_state.admin_logged_in:
        st.markdown('<div class="section-title">Store Manager Authentication</div>', unsafe_allow_html=True)
        col_l1, _ = st.columns([1, 2])
        with col_l1:
            with st.container(border=True):
                user_input = st.text_input("Manager ID", value="", placeholder="Enter authorized ID", key="login_user")
                pass_input = st.text_input("Passcode", value="", placeholder="Enter passcode", type="password", key="login_pass")
                if st.button("Authenticate", type="primary", use_container_width=True):
                    if verify_admin(user_input, pass_input):
                        st.session_state.admin_logged_in = True
                        st.session_state.active_admin = user_input.strip().lower()
                        st.rerun()
                    else:
                        st.error("Authentication failed. Invalid Manager ID or passcode.")
    else:
        top1, top2 = st.columns([5, 1])
        with top1:
            st.caption(f"ACTIVE SESSION: **{st.session_state.active_admin.upper()}**")
        with top2:
            if st.button("Lock Terminal", use_container_width=True):
                st.session_state.admin_logged_in = False
                st.session_state.active_admin = None
                st.rerun()

        col_a1, col_a2 = st.columns([1.25, 1], gap="large")
        with col_a1:
            st.markdown('<div class="section-title">1. Visual Sample Enrollment</div>', unsafe_allow_html=True)
            admin_ctx = webrtc_streamer(
                key="admin_webrtc",
                video_processor_factory=AdminVideoProcessor,
                rtc_configuration=RTC_CONFIG,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True
            )

            c_name, c_price = st.columns(2)
            with c_name:
                new_name = st.text_input("SKU / Class Label", value="Background")
            with c_price:
                new_price = st.number_input("Unit Price (₹)", min_value=0.0, value=0.0, step=5.0)

            if st.button("Capture 15 Multi-Angle Frames", type="primary", use_container_width=True):
                if admin_ctx.video_processor and new_name.strip():
                    clean_name = new_name.strip()
                    with admin_ctx.video_processor.lock:
                        admin_ctx.video_processor.target_name = clean_name
                        admin_ctx.video_processor.captured_tensors = []
                        admin_ctx.video_processor.capture_remaining = 15

                    with st.spinner(f"Capturing 15 frames for {clean_name}..."):
                        time.sleep(1.4)

                    with admin_ctx.video_processor.lock:
                        feats = list(admin_ctx.video_processor.captured_tensors)
                        admin_ctx.video_processor.captured_tensors = []

                    if feats:
                        st.session_state.samples.setdefault(clean_name, []).extend(feats)
                        st.session_state.prices[clean_name] = new_price
                        save_state_to_disk()
                        st.rerun()
                else:
                    st.warning("Click START on the camera feed above before capturing samples.")

        with col_a2:
            st.markdown('<div class="section-title">2. Active SKU Catalog & Weights</div>', unsafe_allow_html=True)
            if st.session_state.samples:
                rows = [{"SKU Class": k, "Frames": len(v), "Unit Price (₹)": f"{st.session_state.prices.get(k, 0.0):.2f}"}
                        for k, v in st.session_state.samples.items()]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                del_target = st.selectbox("Select SKU to Remove", ["Select..."] + list(st.session_state.samples.keys()))
                if st.button("Remove SKU") and del_target != "Select...":
                    del st.session_state.samples[del_target]
                    st.session_state.prices.pop(del_target, None)
                    st.session_state.classifier = None
                    save_state_to_disk()
                    st.rerun()
            else:
                st.info("Catalog empty. Register 'Background' first, followed by retail products.")

            st.divider()
            if st.button("Compile & Save Neural Classifier", type="primary", use_container_width=True):
                if len(st.session_state.samples) < 2:
                    st.error("Minimum 2 classes required ('Background' + 1 product).")
                else:
                    with st.spinner("Optimizing classification head..."):
                        train_custom_head()
                    st.success("Model weights compiled and saved.")

            if st.button("Reset Catalog Database", use_container_width=True):
                st.session_state.samples, st.session_state.prices, st.session_state.class_names = {}, {}, []
                st.session_state.classifier = None
                if os.path.exists(MODEL_FILE):
                    os.remove(MODEL_FILE)
                st.rerun()

with tab_checkout:
    col_c1, col_c2 = st.columns([1.3, 1], gap="large")

    with col_c1:
        st.markdown('<div class="section-title">Optical Scan Zone</div>', unsafe_allow_html=True)
        conf_thresh = st.slider("Detection Confidence (%)", 60, 99, 85) / 100.0
        checkout_ctx = webrtc_streamer(
            key="checkout_webrtc",
            video_processor_factory=CheckoutVideoProcessor,
            rtc_configuration=RTC_CONFIG,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True
        )
        if checkout_ctx.video_processor:
            checkout_ctx.video_processor.conf_thresh = conf_thresh
            checkout_ctx.video_processor.classifier = st.session_state.classifier
            checkout_ctx.video_processor.class_names = list(st.session_state.class_names)

    with col_c2:
        st.markdown('<div class="section-title">Order Summary & Settlement</div>', unsafe_allow_html=True)
        bill_box = st.empty()

        # Manual SKU Entry & Quantity Adjuster
        available_skus = [k for k in st.session_state.prices.keys() if k.lower() != "background"]
        if available_skus:
            with st.expander("Manual Item Entry / Quantity Adjuster", expanded=False):
                m_col1, m_col2 = st.columns([2.2, 1])
                with m_col1:
                    selected_sku = st.selectbox("Select Catalog Item", available_skus, label_visibility="collapsed", key="manual_sku_select")
                with m_col2:
                    if st.button("Add +1", key="manual_add_btn", use_container_width=True):
                        price = st.session_state.prices.get(selected_sku, 0.0)
                        if selected_sku in st.session_state.cart:
                            st.session_state.cart[selected_sku]["qty"] += 1
                        else:
                            st.session_state.cart[selected_sku] = {"price": price, "qty": 1}
                        if st.session_state.checkout_stage == "receipt":
                            st.session_state.checkout_stage = "scanning"
                        st.rerun()

                if st.session_state.cart:
                    st.divider()
                    for item_name in list(st.session_state.cart.keys()):
                        q_col1, q_col2, q_col3 = st.columns([2.5, 1, 1])
                        with q_col1:
                            st.caption(f"**{item_name}** (Qty: {st.session_state.cart[item_name]['qty']})")
                        with q_col2:
                            if st.button("−1", key=f"dec_{item_name}", use_container_width=True):
                                if st.session_state.cart[item_name]["qty"] > 1:
                                    st.session_state.cart[item_name]["qty"] -= 1
                                else:
                                    del st.session_state.cart[item_name]
                                st.rerun()
                        with q_col3:
                            if st.button("Drop", key=f"del_{item_name}", use_container_width=True):
                                del st.session_state.cart[item_name]
                                st.rerun()

        if st.session_state.cart:
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Clear Order", key="clear_cart_btn", use_container_width=True):
                    st.session_state.cart = {}
                    st.session_state.checkout_stage = "scanning"
                    st.rerun()
            with b2:
                if st.button("Proceed to Payment", key="complete_checkout_btn", type="primary", use_container_width=True):
                    st.session_state.checkout_stage = "select_payment"
                    st.rerun()

        if st.session_state.checkout_stage == "select_payment" and st.session_state.cart:
            st.markdown('<div class="section-title" style="margin-top:14px;">Select Settlement Mode</div>', unsafe_allow_html=True)
            pm1, pm2 = st.columns(2)
            with pm1:
                if st.button("UPI Instant QR", key="choose_upi_btn", type="primary", use_container_width=True):
                    st.session_state.checkout_stage = "upi_qr"
                    st.rerun()
            with pm2:
                if st.button("Paid via Cash / Card", key="choose_cash_btn", use_container_width=True):
                    finalize_order("Cash / Card Terminal")
                    st.rerun()

        if st.session_state.checkout_stage == "upi_qr" and st.session_state.cart:
            grand = sum(i["price"] * i["qty"] for i in st.session_state.cart.values()) * 1.05
            with st.container(border=True):
                st.caption(f"UPI VPA: **{MERCHANT_UPI_ID}** • Payable: **₹{grand:.2f}**")
                st.image(generate_upi_qr(MERCHANT_UPI_ID, MERCHANT_NAME, grand), width=200)
                if st.button("Confirm Payment Received", key="confirm_upi_btn", type="primary", use_container_width=True):
                    finalize_order("UPI Digital Settlement")
                    st.rerun()

        if st.session_state.checkout_stage == "receipt" and st.session_state.last_receipt:
            rec = st.session_state.last_receipt
            with st.container(border=True):
                st.markdown(f"**TAX INVOICE • {rec['invoice_id']}**")
                st.caption(f"{rec['timestamp']} • Settled via {rec['payment_method']}")
                st.dataframe(pd.DataFrame(rec["items"]), use_container_width=True, hide_index=True)
                st.markdown(f"""
                    <div class="total-card">
                        <div class="total-row"><span>Subtotal</span><span>₹{rec['subtotal']:.2f}</span></div>
                        <div class="total-row"><span>GST (5%)</span><span>₹{rec['gst']:.2f}</span></div>
                        <div class="grand-total-row">
                            <span class="grand-label">TOTAL PAID</span>
                            <span class="grand-amount">₹{rec['grand_total']:.2f}</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                dl_col, new_col = st.columns(2)
                with dl_col:
                    st.download_button(
                        "Download Invoice",
                        data=rec["text_receipt"],
                        file_name=f"{rec['invoice_id']}.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
                with new_col:
                    if st.button("New Customer Session", key="new_customer_btn", type="primary", use_container_width=True):
                        st.session_state.checkout_stage = "scanning"
                        st.session_state.last_receipt = None
                        st.rerun()

    def render_bill():
        if st.session_state.checkout_stage == "receipt":
            return
        if not st.session_state.cart:
            bill_box.info("Click START on the Optical Scan Zone and hold an item inside the reticle.")
            return
        rows, subtotal = [], 0.0
        for name, info in st.session_state.cart.items():
            line_total = info["price"] * info["qty"]
            subtotal += line_total
            rows.append({
                "Item": name,
                "Qty": info["qty"],
                "Rate (₹)": f"{info['price']:.2f}",
                "Total (₹)": f"{line_total:.2f}"
            })
        gst = subtotal * 0.05
        grand_total = subtotal + gst

        with bill_box.container():
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.markdown(f"""
                <div class="total-card">
                    <div class="total-row"><span>Subtotal</span><span>₹{subtotal:.2f}</span></div>
                    <div class="total-row"><span>GST (5%)</span><span>₹{gst:.2f}</span></div>
                    <div class="grand-total-row">
                        <span class="grand-label">AMOUNT DUE</span>
                        <span class="grand-amount">₹{grand_total:.2f}</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)

    render_bill()

# Poll WebRTC background thread for newly scanned items and refresh cart
@st.fragment(run_every=0.5)
def sync_webrtc_cart():
    if checkout_ctx.state.playing and checkout_ctx.video_processor:
        new_items = []
        with checkout_ctx.video_processor.lock:
            if checkout_ctx.video_processor.scanned_events:
                new_items = list(checkout_ctx.video_processor.scanned_events)
                checkout_ctx.video_processor.scanned_events.clear()

        if new_items:
            for pred_name in new_items:
                price = st.session_state.prices.get(pred_name, 0.0)
                if pred_name in st.session_state.cart:
                    st.session_state.cart[pred_name]["qty"] += 1
                else:
                    st.session_state.cart[pred_name] = {"price": price, "qty": 1}
            if st.session_state.checkout_stage == "receipt":
                st.session_state.checkout_stage = "scanning"
            st.rerun()

sync_webrtc_cart()
