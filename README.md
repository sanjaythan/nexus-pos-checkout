# NEXUS POS — The Autonomous Retail Checkout System

An AI-powered, barcode-free self-checkout terminal built with **Few-Shot Transfer Learning**, **OpenCV**, and **Streamlit**. Designed to solve the retail cold-start problem, NEXUS POS enables store managers to enroll brand-new SKUs using just 15 multi-angle frames and retrain the classification head on CPU in under 2 seconds without requiring retraining a heavy object detection backbone.

## Key Features used in this project

- **Zero-Retraining SKU Enrollment:** Uses a frozen `MobileNetV3-Small` feature extractor (576-D L2-normalized embeddings) paired with a dynamically trained PyTorch linear classification head (`Adam` + `CrossEntropyLoss`).
- **False-Positive & Duplicate Prevention:** Integrates an explicit `Background` rejection class alongside a temporal stability state machine (10-frame hold verification and 2.5s cooldown debouncing).
- **Role-Based Admin Security:** Protects catalog enrollment and model compilation behind SHA-256 hashed multi-admin authentication (`hashlib`).
- **Complete POS & Settlement Workflow:** Includes manual SKU entry/quantity overrides, automated 5% GST calculation, downloadable tax invoices, and dynamic NPCI-compliant UPI QR code generation.

## Tech Stack used in this project

- **Computer Vision & Deep Learning:** PyTorch, Torchvision (`MobileNetV3`), OpenCV, Pillow
- **Frontend & POS Interface:** Streamlit, Custom CSS, Pandas, NumPy
- **Payments & Security:** `qrcode` (NPCI UPI URI standard), SHA-256 Cryptographic Hashing

## How to make it work?

1. **Clone the repository**
   ```bash
   git clone https://github.com
   cd nexus-pos-checkout
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the terminal**
   ```bash
   streamlit run smart_checkout_pro.py
   ```

4. **First-Time Calibration**
   - Open the **Catalog & Model Management** tab and log in with an authorized manager ID.
   - Enroll a **`Background`** class (Price `₹0`) with an empty scan zone so ambient room/user features are ignored.
   - Enroll your physical retail items (15 multi-angle frames each) and click **Compile & Save Neural Classifier**.
