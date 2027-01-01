import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import streamlit as st
import cv2
import torch
torch.set_num_threads(1)
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import numpy as np
import pandas as pd
import hashlib
import random
from datetime import datetime
from PIL import Image
import qrcode
from io import BytesIO
from camera_input_live import camera_input_live
from theme import apply_kiosk_theme, render_header, draw_modern_reticle, enforce_desktop_only
import gc
st.set_page_config(page_title="NEXUS POS | Cloud Terminal", layout="wide")
apply_kiosk_theme()
enforce_desktop_only()

MODEL_FILE = "retail_model.pt"
MERCHANT_UPI_ID = "t.sanjay2008@okhdfcbank"
MERCHANT_NAME = "NEXUS Retail Terminal"

AUTHORIZED_ADMINS = {
    "sanjay": "5e58e6d05e69e2e92447f60c9471fc5bae1aa0ba50b26ce4148e68599f8a6b11",
    "admin2": "291caf06e3e26dca34aa82090c5df03446a56b211e7b828c59fdd7307213b214",
    "admin3": "cdc79f4793a0e692352a3c459fc898a36d9e871c330aa610f2147ab59c8f3c10",
    "admin4": "4b7afac7c68b614f83944a62233f21183a4935840de034b4e73a8e770dfffdfc",
}

def verify_admin(username: str, password: str) -> bool:
    u = username.strip().lower()
    if not u or not password or u not in AUTHORIZED_ADMINS:
        return False
    return hashlib.sha256(password.encode()).hexdigest() == AUTHORIZED_ADMINS[u]

@st.cache_resource
def load_backbone():
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier = nn.Identity()
    model.eval()
    return model, weights.transforms()

backbone, preprocess = load_backbone()

def build_head(n):
    return nn.Sequential(nn.Linear(576, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, n))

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
    st.session_state.capture_left = 0
    st.session_state.capture_target = ""
    st.session_state.capture_price = 0.0
    load_state_from_disk()
    st.session_state.initialized = True

render_header(st.session_state.classifier is not None)

def extract_features_from_pil(pil_img):
    tensor = preprocess(pil_img.convert("RGB")).unsqueeze(0)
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
    opt = optim.Adam(head.parameters(), lr=0.005)
    loss_fn = nn.CrossEntropyLoss()
    head.train()
    for _ in range(90):
        opt.zero_grad()
        loss = loss_fn(head(X), y)
        loss.backward()
        opt.step()
    head.eval()
    st.session_state.classifier = head
    st.session_state.class_names = names
    save_state_to_disk()
def generate_upi_qr(vpa, name, amount):
    uri = f"upi://pay?pa={vpa}&pn={name.replace(' ', '%20')}&am={amount:.2f}&cu=INR"
    qr = qrcode.QRCode(version=1, box_size=8, border=2)
    qr.add_data(uri)
    qr.make(fit=True)
    buf = BytesIO()
    qr.make_image(fill_color="#0F172A", back_color="#FFFFFF").save(buf, format="PNG")
    return buf.getvalue()

def finalize_order(method):
    now = datetime.now()
    inv = f"INV-{now.strftime('%Y%m%d')}-{random.randint(1000, 9999)}"
    items, sub = [], 0.0
    for k, v in st.session_state.cart.items():
        amt = v["price"] * v["qty"]
        sub += amt
        items.append({"Product": k, "Qty": v["qty"], "Rate": v["price"], "Amount": amt})
    gst, total = sub * 0.05, sub * 1.05
    txt = f"NEXUS RETAIL TERMINAL\nInvoice: {inv} | {now.strftime('%d-%b-%Y %I:%M %p')}\nPaid via: {method}\n"
    txt += "\n".join(f"{i['Product']} x{i['Qty']} = Rs.{i['Amount']:.2f}" for i in items)
    txt += f"\nSubtotal: Rs.{sub:.2f} | GST(5%): Rs.{gst:.2f} | TOTAL: Rs.{total:.2f}"
    st.session_state.last_receipt = {
        "invoice_id": inv, "timestamp": now.strftime("%d-%b-%Y %I:%M %p"),
        "payment_method": method, "items": items, "subtotal": sub,
        "gst": gst, "grand_total": total, "text_receipt": txt
    }
    st.session_state.cart = {}
    st.session_state.checkout_stage = "receipt"

tab_checkout, tab_admin = st.tabs(["Self-Checkout Terminal", "Catalog & Model Management"])

with tab_admin:
    if not st.session_state.admin_logged_in:
        u = st.text_input("Manager ID", key="login_user")
        p = st.text_input("Passcode", type="password", key="login_pass")
        if st.button("Authenticate", type="primary"):
            if verify_admin(u, p):
                st.session_state.admin_logged_in = True
                st.session_state.active_admin = u.strip().lower()
                st.rerun()
            else:
                st.error("Invalid credentials.")
    else:
        if st.button("Lock Terminal"):
            st.session_state.admin_logged_in = False
            st.rerun()
        c1, c2 = st.columns([1.2, 1])
        with c1:
            lbl = st.text_input("SKU Label", value="Background")
            prc = st.number_input("Price (₹)", min_value=0.0, value=0.0, step=5.0)
            if st.button("Start 10-Frame Capture", type="primary"):
                if lbl.strip():
                    st.session_state.capture_left = 10
                    st.session_state.capture_target = lbl.strip()
                    st.session_state.capture_price = prc
            if st.toggle("Enable Enrollment Camera", key="admin_cam_on"):
                snap = camera_input_live(debounce=1200, key="admin_live")
                if snap and st.session_state.capture_left > 0:
                    pil = Image.open(snap)
                    w, h = pil.size
                    feat = extract_features_from_pil(pil.crop((w//2-130, h//2-130, w//2+130, h//2+130)))
                    t = st.session_state.capture_target
                    st.session_state.samples.setdefault(t, []).append(feat)
                    st.session_state.prices[t] = st.session_state.capture_price
                    st.session_state.capture_left -= 1
                    st.info(f"Capturing {t}: {10 - st.session_state.capture_left}/10")
                    if st.session_state.capture_left == 0:
                        save_state_to_disk()
                        st.success(f"Saved {t}!")
        with c2:
            if st.session_state.samples:
                st.dataframe(pd.DataFrame([{"SKU": k, "Samples": len(v), "Price": st.session_state.prices.get(k, 0)} for k, v in st.session_state.samples.items()]), hide_index=True)
            if st.button("Compile & Save Model", type="primary"):
                if len(st.session_state.samples) >= 2:
                    train_custom_head()
                    st.success("Model compiled!")
with tab_checkout:
    col1, col2 = st.columns([1.3, 1], gap="large")

    @st.fragment
    def live_scanner_panel():
                c_t1, c_t2 = st.columns([1, 1.5])
        with c_t1:
            scanner_active = st.toggle("Enable Scanner", value=True, key="scan_toggle")
        with c_t2:
            thresh = st.slider("Confidence (%)", 60, 99, 80, label_visibility="collapsed") / 100.0

        if not scanner_active:
            st.info("Scanner paused. Toggle 'Enable Scanner' to resume optical detection.")
            return

        snap = camera_input_live(debounce=900, show_controls=False, key="checkout_live")

        hud = st.empty()
        if snap and st.session_state.classifier is not None:
            pil = Image.open(snap)
            bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            h, w, _ = bgr.shape
            x1, y1, x2, y2 = w//2 - 130, h//2 - 130, w//2 + 130, h//2 + 130
            feat = extract_features_from_pil(pil.crop((x1, y1, x2, y2))).unsqueeze(0)
            with torch.no_grad():
                probs = torch.softmax(st.session_state.classifier(feat), dim=1).squeeze()
                conf, idx = torch.max(probs, dim=0)
                pred, score = st.session_state.class_names[idx.item()], conf.item()
            if pred != "Background" and score >= thresh:
                color, msg = (52, 211, 153), f"{pred.upper()} {score*100:.0f}%"
                st.session_state.hold = st.session_state.get("hold", 0) + 1 if st.session_state.get("seen") == pred else 1
                st.session_state.seen = pred
                if st.session_state.hold == 2:
                    p = st.session_state.prices.get(pred, 0.0)
                    item = st.session_state.cart.setdefault(pred, {"price": p, "qty": 0})
                    item["qty"] += 1
                    st.session_state.checkout_stage = "scanning"
                    st.rerun()
            else:
                st.session_state.hold, st.session_state.seen = 0, None
                color, msg = (148, 163, 184), "READY TO SCAN"
            draw_modern_reticle(bgr, x1, y1, x2, y2, color, msg)
            hud.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            gc.collect()

    with col1:
        live_scanner_panel()

    with col2:
        skus = [k for k in st.session_state.prices if k.lower() != "background"]
        if skus:
            with st.expander("Manual Entry / Adjust"):
                sel = st.selectbox("Item", skus, label_visibility="collapsed")
                if st.button("Add +1"):
                    item = st.session_state.cart.setdefault(sel, {"price": st.session_state.prices[sel], "qty": 0})
                    item["qty"] += 1
                    st.rerun()
        if st.session_state.cart:
            rows = [{"Item": k, "Qty": v["qty"], "Total": f"₹{v['price']*v['qty']:.2f}"} for k, v in st.session_state.cart.items()]
            sub = sum(v["price"] * v["qty"] for v in st.session_state.cart.values())
            grand = sub * 1.05
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.markdown(f"### Total Due: ₹{grand:.2f}")
            c_a, c_b = st.columns(2)
            if c_a.button("Clear"):
                st.session_state.cart = {}
                st.rerun()
            if c_b.button("Pay Now", type="primary"):
                st.session_state.checkout_stage = "pay"
        if st.session_state.checkout_stage == "pay" and st.session_state.cart:
            grand = sum(v["price"] * v["qty"] for v in st.session_state.cart.values()) * 1.05
            if st.button("UPI QR", type="primary"):
                st.session_state.checkout_stage = "qr"
            if st.button("Cash / Card"):
                finalize_order("Cash / Card")
                st.rerun()
        if st.session_state.checkout_stage == "qr" and st.session_state.cart:
            grand = sum(v["price"] * v["qty"] for v in st.session_state.cart.values()) * 1.05
            st.image(generate_upi_qr(MERCHANT_UPI_ID, MERCHANT_NAME, grand), width=200)
            if st.button("Confirm Paid", type="primary"):
                finalize_order("UPI")
                st.rerun()
        if st.session_state.checkout_stage == "receipt" and st.session_state.last_receipt:
            rec = st.session_state.last_receipt
            st.success(f"Paid ₹{rec['grand_total']:.2f} ({rec['invoice_id']})")
            st.download_button("Download Receipt", rec["text_receipt"], file_name=f"{rec['invoice_id']}.txt")
            if st.button("New Customer"):
                st.session_state.checkout_stage = "scanning"
                st.rerun()
